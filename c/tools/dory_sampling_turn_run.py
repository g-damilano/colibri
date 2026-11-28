#!/usr/bin/env python3
"""Paired real native-gateway sampled turns; no permanent HTTP server or raw text."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_build(engine, manifest, source=ROOT / "qwen36_sample.h"):
    artifacts = manifest["artifact_sha256"]
    if (digest(engine) != artifacts.get(Path(engine).name)
            or digest(Path(engine).parent / "coli_cuda.dll") != artifacts.get("coli_cuda.dll")
            or digest(source) != manifest["source_sha256"].get("c/qwen36_sample.h")
            or "DORY_CPU_SAMPLE_RADIX" not in Path(source).read_text(encoding="utf-8")):
        raise ValueError("sampler candidate build/source identity mismatch")


def signature(case):
    return (case["text_sha256"], case["stats"]["completion_tokens"],
            case["stats"]["prompt_tokens"], case["stats"].get("length_limited"))


def verify_snapshot(snapshot, model):
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    link = config.get("colibri_gguf", {})
    if (config.get("model_type") != "dory" or link.get("mode") != "link"
            or not isinstance(link.get("source"), str)
            or Path(link["source"]).resolve() != model.resolve()):
        raise ValueError("snapshot does not link the declared original Dory GGUF")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--design", choices=("factorial", "radix_only"), default="factorial")
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--workload", choices=("screen", "confirmation"), default="screen")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.repeats < 1 or not 8 <= args.tokens <= 64:
        p.error("positive repeats and 8..64 output tokens required")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    verify_build(args.engine, manifest)
    import openai_server as gateway
    from family_registry import resolve_model
    verify_snapshot(args.snapshot, args.model)
    family = resolve_model(args.snapshot).descriptor
    if family.id != "dory":
        p.error("validated Dory model required")
    gateway.ARCH = family.id
    identity = dict(engine_sha256=digest(args.engine),
                    backend_sha256=digest(args.engine.parent / "coli_cuda.dll"),
                    sampler_source_sha256=digest(ROOT / "qwen36_sample.h"),
                    runner_sha256=digest(__file__), model_sha256=digest(args.model),
                    snapshot_config_sha256=digest(args.snapshot / "config.json"),
                    tokenizer_sha256=digest(args.snapshot / "tokenizer.json"),
                    tokens=args.tokens, repeats=args.repeats, design=args.design, seed=args.seed,
                    workload=args.workload)
    result = dict(passed=False, identity=identity, pairs=[], summary=[],
                  limitations="Real native Colibri gateway turns, not HTTP/OpenCode agent latency. "
                  "Warm prefix-hit calls; startup/warmup separate. Existing process RNG/call order "
                  "preserved, not a new per-request seed feature. No generated text published.")
    if args.resume:
        result = json.loads(args.out.read_text(encoding="utf-8"))
        if result["identity"] != identity:
            raise ValueError("resume artifact/workload identity changed")
    elif args.out.exists():
        raise ValueError("refuse to overwrite existing evidence without --resume")

    def save():
        temp = args.out.with_suffix(args.out.suffix + ".tmp")
        temp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, args.out)

    save()
    text = "List the integers 1 through 50 separated by commas, with no explanation."
    prompts = {"short": text, "long": "Reference item: alpha beta gamma delta.\n" * 160 + text}
    if args.workload == "confirmation":
        text = "Write the integers from 51 to 100 in ascending order, separated by spaces."
        prompts = {"short": text, "long": "Reference item: epsilon zeta eta theta.\n" * 160 + text}
    completed = {(x["block"], x["repeat"]) for x in result["pairs"]}
    for repeat in range(args.repeats):
        for block_index, (block, content) in enumerate(prompts.items()):
            rng = random.Random(args.seed + block_index + 2 * (repeat // 2))
            decoders = [0, 1] if args.design == "factorial" else [1]
            rng.shuffle(decoders)
            cells = []
            for decode in decoders:
                modes = [0, 1]
                rng.shuffle(modes)
                cells.extend((decode, mode) for mode in modes)
            if repeat % 2:
                cells.reverse()
            if (block, repeat) in completed:
                continue
            prompt = gateway.render_chat_dory([{"role": "user", "content": content}])
            pair = []
            for decode, enabled in cells:
                env = dict(os.environ, CTX="2048", DORY_LOOPS="4", COLI_CUDA="1",
                           GQ_EXACT="1", DORY_CUDA_RESIDENT="1", COLI_CUDA_F32T="0",
                           DORY_PREFILL_BATCH="8", DORY_KV_CACHE="per_loop",
                           DORY_PREFIX_REUSE="1", DORY_CUDA_TIMING="0",
                           COLI_CUDA_BD_FLOAT_PACKED="1", COLI_CUDA_BD_FLOAT_PACKED_DECODE=str(decode),
                           DORY_CPU_SAMPLE_RADIX=str(enabled))
                for knob in ("DORY_ACTIVITY_DLL", "DORY_ACTIVITY_OUT", "COLI_LOGIT_DUMP",
                             "COLI_CUDA_BD_FLOAT_STATIC", "COLI_CUDA_BD_FLOAT_SUMS",
                             "COLI_CUDA_DORY_ATTN_FUSED", "DORY_CUDA_WEIGHT_ARENA",
                             "DORY_CUDA_GROUP_PROJECTIONS"):
                    env.pop(knob, None)
                start = time.perf_counter()
                engine = gateway.Engine(args.engine.resolve(), args.snapshot.resolve(), env=env,
                                        max_tokens=args.tokens, family=family)
                startup = time.perf_counter() - start
                cases = []
                try:
                    start = time.perf_counter()
                    engine.generate(prompt, 2, 0.0, 1.0, lambda _: None)
                    warmup = time.perf_counter() - start
                    for name, temperature, top_p in (("greedy", 0., 1.),
                                                      ("nucleus", .7, .9),
                                                      ("full_sort", .7, 1.)):
                        chunks, times = [], []
                        start = time.perf_counter()

                        def receive(chunk):
                            chunks.append(chunk)
                            times.append(time.perf_counter() - start)

                        stats = engine.generate(prompt, args.tokens, temperature, top_p, receive)
                        elapsed = time.perf_counter() - start
                        count = stats["completion_tokens"]
                        if not 0 < count <= args.tokens or not times:
                            raise ValueError("missing sampled output/count")
                        if (block == "long" and stats["prompt_tokens"] < 1025
                                or block == "short" and stats["prompt_tokens"] > 128):
                            raise ValueError("prompt did not exercise declared history block")
                        intervals = [b - a for a, b in zip(times, times[1:])]
                        cases.append(dict(name=name, temperature=temperature, top_p=top_p,
                                          text_sha256=hashlib.sha256("".join(chunks).encode()).hexdigest(),
                                          chunks=len(chunks), wall_seconds=elapsed,
                                          wall_tok_s=count / elapsed, ttft_seconds=times[0],
                                          median_chunk_interval_seconds=statistics.median(intervals)
                                          if intervals else None, stats=stats))
                finally:
                    engine.close()
                pair.append(dict(enabled=bool(enabled), decode_enabled=bool(decode), startup_seconds=startup,
                                 warmup_seconds=warmup, cases=cases))
            for arm in pair[1:]:
                for a, b in zip(pair[0]["cases"], arm["cases"]):
                    if signature(a) != signature(b):
                        result["failed_pair"] = dict(block=block, repeat=repeat, case=a["name"])
                        save()
                        raise ValueError("native sampled text/count/stop parity failed")
            result["pairs"].append(dict(block=block, repeat=repeat, cases=pair,
                                        native_text_count_stop_match=True))
            save()
            print(f"PASS sampled turn block {block}/{repeat}: {len(pair)} cells", flush=True)
    result["summary"] = []
    for block in prompts:
        for name in ("greedy", "nucleus", "full_sort"):
            levels = [(d, s) for d in ((False, True) if args.design == "factorial" else (True,))
                      for s in (False, True)]
            rows = {(d, s): [c for pair in result["pairs"] if pair["block"] == block
                            for arm in pair["cases"] if (arm["decode_enabled"], arm["enabled"]) == (d, s)
                            for c in arm["cases"] if c["name"] == name] for d, s in levels}
            rates = {level: statistics.median(c["wall_tok_s"] for c in cs)
                     for level, cs in rows.items()}
            base = (False, False) if args.design == "factorial" else (True, False)
            row = dict(block=block, case=name, cells=[
                dict(decode_enabled=d, radix_enabled=s, median_wall_tok_s=rates[d, s])
                for d, s in levels], combined_change_percent=100 * (rates[True, True] / rates[base] - 1))
            if args.design == "factorial":
                latency = {key: 1 / value for key, value in rates.items()}
                row["latency_interaction_seconds_per_token"] = (
                    latency[True, True] - latency[True, False]
                    - latency[False, True] + latency[False, False])
                row["throughput_interaction_ratio"] = (
                    rates[True, True] * rates[False, False]
                    / (rates[True, False] * rates[False, True]))
            result["summary"].append(row)
            print(json.dumps(row), flush=True)
    result["passed"] = True
    save()


if __name__ == "__main__":
    main()
