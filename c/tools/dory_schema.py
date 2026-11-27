"""Validated Dory metadata and tensor contract, in GGUF dimension order."""
import math

from gguf_reader import GGUFError


def dory_config(meta, tensors, overrides=None):
    def need(name):
        key = "dory." + name
        if key not in meta:
            raise GGUFError("Dory metadata lacks " + key)
        return meta[key]

    def integer(name, maximum=1048576):
        value = need(name)
        if type(value) is not int or not 0 < value <= maximum:
            raise GGUFError("invalid Dory " + name)
        return value

    def positive(name):
        value = need(name)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise GGUFError("invalid Dory " + name)
        return float(value)

    if meta.get("general.architecture") != "dory":
        raise GGUFError("not a Dory GGUF")
    layers = integer("block_count", 512)
    ni = integer("input_layer_count", 512)
    nr = integer("recurrent_layer_count", 512)
    no = integer("output_layer_count", 512)
    loops = integer("num_loops", 4)
    pattern, profile = need("layer_pattern"), need("rope.profile")
    if (ni + nr + no != layers or ni + nr * loops + no > 512 or
            not isinstance(pattern, str) or len(pattern) != layers or
            set(pattern) - set("S*-") or "S" not in pattern or "*" not in pattern or
            not isinstance(profile, list) or len(profile) != layers or
            any(type(p) is not int or p not in (1, 2) for p in profile)):
        raise GGUFError("invalid Dory recurrence/pattern/RoPE profile")
    cache = meta.get("dory.recurrent_kv_cache_mode", "per_loop")
    if cache not in ("per_loop", "last_loop"):
        raise GGUFError("invalid Dory recurrent_kv_cache_mode")
    d = integer("embedding_length", 65536)
    f = integer("feed_forward_length")
    nh, nk = integer("attention.head_count", 1024), integer("attention.head_count_kv", 1024)
    hd = integer("attention.key_length", 4096)
    if (nh % nk or integer("attention.value_length", 4096) != hd or
            integer("rope.dimension_count", 4096) != hd or hd % 2):
        raise GGUFError("invalid Dory attention dimensions")
    q, k = nh * hd, nk * hd
    emb = tensors.get("token_embd.weight")
    if not emb or len(emb["dims"]) != 2 or not 0 < emb["dims"][1] <= 1048576:
        raise GGUFError("invalid Dory token embedding")
    vocab = emb["dims"][1]
    expected = {"token_embd.weight": [d, vocab], "output.weight": [d, vocab],
                "output_scale.weight": [vocab]}
    for p, kind in enumerate(pattern):
        prefix = f"blk.{p}."
        roles = {"residual_alpha": [d]}
        if kind == "-":
            roles.update(ffn_gate=[d, f], ffn_up=[d, f], ffn_down=[f, d],
                         ffn_gate_scale=[f], ffn_up_scale=[f])
        else:
            roles.update(attn_q=[d, q], attn_k=[d, k], attn_v=[d, k],
                         attn_gate=[d, q], attn_output=[q, d],
                         attn_qk_scale=[q], attn_gate_scale=[q])
        expected.update({prefix + name + ".weight": dims for name, dims in roles.items()})
    for name, dims in expected.items():
        tensor = tensors.get(name)
        if not tensor or tensor["dims"] != dims:
            raise GGUFError(f"Dory tensor {name}: expected GGUF shape {dims}")
        allowed = (0, 1, 30) if len(dims) == 1 else (0, 1, 13, 14, 30)
        if tensor["ggml_type"] not in allowed:
            raise GGUFError(f"Dory tensor {name}: unsupported type {tensor['ggml_type']}")
    extra = set(tensors) - set(expected)
    if extra:
        raise GGUFError("unconsumed Dory tensors: " + ", ".join(sorted(extra)))
    cfg = {
        "model_type": "dory", "architectures": ["DoryForCausalLM"],
        "hidden_size": d, "intermediate_size": f, "vocab_size": vocab,
        "num_hidden_layers": layers, "num_attention_heads": nh,
        "num_key_value_heads": nk, "head_dim": hd,
        "input_layer_count": ni, "recurrent_layer_count": nr,
        "output_layer_count": no, "num_loops": loops,
        "layer_pattern": pattern, "rope_profile": profile,
        "recurrent_kv_cache_mode": cache,
        "max_position_embeddings": integer("context_length"),
        "sliding_window": integer("attention.sliding_window"),
        "rope_theta": positive("rope.freq_base"),
        "rope_theta_2": positive("rope.freq_base_2"),
        "init_std": positive("init_std"), "alpha_init": positive("alpha_init"),
        "gate_init": positive("gate_init"), "tie_word_embeddings": False,
    }
    return cfg, layers
