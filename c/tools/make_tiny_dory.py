#!/usr/bin/env python3
"""Independent deterministic Dory fixtures (no downloaded weights)."""
import argparse
import math
import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.gguf_fixture import _encode_string, _encode_value


def tiny_dory(path, pattern="S-*-S-", window=2, *, geometry=(8, 16, 2, 1, 8, 32), matrix_type=0):
    d, f, nh, nk, hd, vocab = geometry
    if (any(not isinstance(x, int) or isinstance(x, bool) or x < 1 for x in geometry)
            or hd % 2 or nh % nk or matrix_type not in (0, 30)):
        raise ValueError("invalid tiny Dory geometry/matrix type")
    if len(pattern)!=6 or set(pattern)-set("S*-") or "S" not in pattern or "*" not in pattern or window<1:
        raise ValueError("invalid tiny Dory pattern/window")
    meta = [(8, "general.architecture", "dory")]
    integers = {
        "block_count": 6, "embedding_length": d, "feed_forward_length": f,
        "attention.head_count": nh, "attention.head_count_kv": nk,
        "attention.key_length": hd, "attention.value_length": hd,
        "rope.dimension_count": hd, "attention.sliding_window": window,
        "context_length": 2048, "input_layer_count": 2,
        "recurrent_layer_count": 2, "output_layer_count": 2, "num_loops": 2,
    }
    meta += [(4, "dory." + key, value) for key, value in integers.items()]
    meta += [(6, "dory." + key, value) for key, value in {
        "rope.freq_base": 10000., "rope.freq_base_2": 100.,
        "init_std": .02, "alpha_init": .1, "gate_init": 2.,
    }.items()]
    meta += [(8, "dory.layer_pattern", pattern),
             (9, "dory.rope.profile", (4, [2, 1, 1, 1, 2, 1])),
             (8, "dory.recurrent_kv_cache_mode", "per_loop"),
             (8, "tokenizer.ggml.model", "gpt2"),
             (8, "tokenizer.ggml.pre", "gpt-2"),
             (9, "tokenizer.ggml.tokens", (8, ["<|endoftext|>"] + [f"t{i}" for i in range(1, vocab)])),
             (9, "tokenizer.ggml.token_type", (5, [3] + [1] * (vocab - 1))),
             (9, "tokenizer.ggml.merges", (8, [])),
             (4, "tokenizer.ggml.bos_token_id", 0),
             (4, "tokenizer.ggml.eos_token_id", 0)]
    rng = random.Random(73471)
    tensors = []

    def tensor(name, dims, scale=False):
        n = math.prod(dims)
        values = [rng.uniform(.015, .025) if scale else rng.uniform(-.3, .3) for _ in range(n)]
        kind = matrix_type if len(dims) == 2 else 0
        if kind == 30:
            bits = [struct.unpack("<I", struct.pack("<f", x))[0] for x in values]
            payload = struct.pack("<%dH" % n, *[((x + 0x7FFF + ((x >> 16) & 1)) >> 16) for x in bits])
        else:
            payload = struct.pack("<%df" % n, *values)
        tensors.append((name + ".weight", dims, payload, kind))

    tensor("token_embd", [d, vocab])
    tensor("output", [d, vocab])
    tensor("output_scale", [vocab], True)
    for i, kind in enumerate(pattern):
        tensor(f"blk.{i}.residual_alpha", [d], True)
        if kind == "-":
            for name, dims in (("ffn_gate", [d, f]), ("ffn_up", [d, f]), ("ffn_down", [f, d])):
                tensor(f"blk.{i}.{name}", dims)
            for name in ("ffn_gate_scale", "ffn_up_scale"):
                tensor(f"blk.{i}.{name}", [f], True)
        else:
            for name, dims in (("attn_q", [d, nh * hd]), ("attn_k", [d, nk * hd]),
                               ("attn_v", [d, nk * hd]), ("attn_gate", [d, nh * hd]),
                               ("attn_output", [nh * hd, d])):
                tensor(f"blk.{i}.{name}", dims)
            for name in ("attn_qk_scale", "attn_gate_scale"):
                tensor(f"blk.{i}.{name}", [nh * hd], True)
    data = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for kind, key, value in meta:
        data += _encode_string(key) + struct.pack("<I", kind) + _encode_value(kind, value)
    offset = 0
    for name, dims, payload, kind in tensors:
        data += (_encode_string(name) + struct.pack("<I", len(dims)) +
                 struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<IQ", kind, offset))
        offset += (len(payload) + 31) // 32 * 32
    data += bytes((-len(data)) % 32)
    for _, _, payload, _ in tensors:
        data += payload + bytes((-len(payload)) % 32)
    path.write_bytes(data)
    return len(tensors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(f"{tiny_dory(args.out)} FP32 tensors -> {args.out}")
