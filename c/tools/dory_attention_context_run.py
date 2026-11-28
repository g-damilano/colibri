#!/usr/bin/env python3
"""Paired packed-engine prefill timings across context lengths; no model copies.

Requires profilers supporting --last-logits-out. Qualifies exact complete-vector
identity against the retained engine, not an independent long-context oracle.
Raw stdout/stderr and logits remain private in --scratch.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", default="64,256,1025")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--resume", action="store_true",
                        help="Validate saved artifacts and resume complete-pair checkpoints only")
    parser.add_argument("--selector", choices=("COLI_CUDA_DORY_ATTN_FUSED", "DORY_CUDA_WEIGHT_ARENA",
                                              "COLI_CUDA_BD_FLOAT_PACKED"),
                        default="COLI_CUDA_DORY_ATTN_FUSED")
    args = parser.parse_args()
    lengths = list(dict.fromkeys(int(x) for x in args.tokens.split(",")))
    if not lengths or any(n < 1 or n >= 131072 for n in lengths):
        parser.error("positive token lengths below 131072 required")
    if not 1 <= args.batch <= 128 or args.repeats < 4 or args.repeats % 2:
        parser.error("batch 1..128 and even repeats >=4 required")
    args.scratch.mkdir(parents=True, exist_ok=args.resume)
    result = {"passed": False, "cases": [], "summary": [],
              "batch": args.batch, "repeats": args.repeats, "selector": args.selector,
              "artifacts": {name: {"engine_sha256": digest(engine),
                                   "backend_sha256": digest(engine.parent / "coli_cuda.dll")}
                            for name, engine in (("baseline", args.baseline),
                                                 ("candidate", args.candidate))},
              "limitations": "Same tokens/depth/cache/capacity within each pair; full final vectors must be bitwise identical. This extends validated retained-engine parity, not an independent long-context oracle. Only final logits written after timed prefill. Alternating mode order; no tracers/device timing. Not HTTP/agent latency or a measured hardware ceiling."}
    completed = set()
    if args.resume:
        saved = json.loads(args.out.read_text(encoding="utf-8"))
        if saved.get("selector", "COLI_CUDA_DORY_ATTN_FUSED") != args.selector:
            raise ValueError("resume selector changed")
        for key in ("batch", "repeats", "artifacts"):
            if saved[key] != result[key]:
                raise ValueError("resume configuration/artifacts changed: " + key)
        if saved.get("failed_case") or saved.get("failed_bitwise_pair"):
            raise ValueError("cannot resume a failed numerical/process gate")
        if "requested_lengths" in saved and saved["requested_lengths"] != lengths:
            raise ValueError("resume token lengths changed")
        pairs = {}
        for case in saved["cases"]:
            tokens, repeat, mode = case["tokens"], case["repeat"], case["mode"]
            if tokens not in lengths or not 0 <= repeat < args.repeats or mode not in ("baseline", "candidate"):
                raise ValueError("invalid saved case")
            logits = args.scratch / f"{tokens}-{repeat}-{mode}.f32"
            if digest(logits) != case["logits_sha256"]:
                raise ValueError("saved complete-vector artifact changed")
            pair = pairs.setdefault((tokens, repeat), {})
            if mode in pair:
                raise ValueError("duplicate saved case")
            pair[mode] = logits
        for key, pair in pairs.items():
            if set(pair) != {"baseline", "candidate"}:
                raise ValueError("saved checkpoint has an incomplete recorded pair")
            if pair["baseline"].read_bytes() != pair["candidate"].read_bytes():
                raise ValueError("saved complete vectors differ")
            completed.add(key)
        result = saved
        result["resumed_after_interruption"] = True
    result["requested_lengths"] = lengths

    def save():
        pending = args.out.with_name(args.out.name + ".tmp")
        pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        pending.replace(args.out)

    for tokens in lengths:
        for repeat in range(args.repeats):
            if (tokens, repeat) in completed:
                continue
            outputs = []
            modes = [("baseline", args.baseline), ("candidate", args.candidate)]
            for name, engine in modes if repeat % 2 == 0 else reversed(modes):
                key = f"{tokens}-{repeat}-{name}"
                logits = args.scratch / (key + ".f32")
                env = dict(os.environ, GQ_EXACT="1", DORY_CUDA_RESIDENT="1",
                           DORY_PREFILL_BATCH=str(args.batch), DORY_CUDA_TIMING="0",
                           COLI_CUDA_F32T="0")
                for knob in ("DORY_ACTIVITY_DLL", "DORY_ACTIVITY_OUT",
                             "COLI_CUDA_BD_FLOAT_STATIC", "COLI_CUDA_BD_FLOAT_SUMS",
                             "COLI_CUDA_DORY_ATTN_FUSED", "DORY_CUDA_WEIGHT_ARENA",
                             "COLI_CUDA_BD_FLOAT_PACKED"):
                    env.pop(knob, None)
                env[args.selector] = "1" if name == "candidate" else "0"
                command = [str(engine.resolve()), str(args.model.resolve()), "4", "per_loop",
                           str(max(256, tokens + 1)), str(tokens), "--prefill",
                           "--last-logits-out", str(logits.resolve())]
                process = subprocess.run(command, env=env, capture_output=True, timeout=1800)
                (args.scratch / (key + ".stdout")).write_bytes(process.stdout)
                (args.scratch / (key + ".stderr")).write_bytes(process.stderr)
                if process.returncode:
                    result["failed_case"] = {"tokens": tokens, "repeat": repeat, "mode": name,
                                             "exit_code": process.returncode}
                    save()
                    raise RuntimeError(f"{key}: inspect private logs; no fallback")
                qpc = json.loads(next(s for s in process.stdout.decode().splitlines() if s.startswith("{")))
                if qpc["execution"] != "resident" or qpc["output_projection_calls"] != 1:
                    raise AssertionError("required resident final-logit prefill schedule changed")
                if args.selector == "DORY_CUDA_WEIGHT_ARENA" and qpc.get("gpu_weight_arena", False) != (name == "candidate"):
                    raise AssertionError("requested weight arena mode not active")
                result["cases"].append(dict(tokens=tokens, repeat=repeat, mode=name, qpc=qpc,
                                            logits_sha256=digest(logits)))
                outputs.append(logits.read_bytes())
            if outputs[0] != outputs[1]:
                result["failed_bitwise_pair"] = dict(tokens=tokens, repeat=repeat)
                save()
                raise ValueError("complete final vectors changed")
            save()
        medians = {}
        for name in ("baseline", "candidate"):
            medians[name] = statistics.median(c["qpc"]["tokens_per_second"] for c in result["cases"]
                                             if c["tokens"] == tokens and c["mode"] == name)
        row = dict(tokens=tokens, **medians, candidate_change_percent=100 * (medians["candidate"] / medians["baseline"] - 1))
        result["summary"] = [old for old in result["summary"] if old["tokens"] != tokens]
        result["summary"].append(row)
        print(json.dumps(row), flush=True)
        save()
    result.update(passed=True, model_sha256=digest(args.model),
                  runner_sha256=digest(Path(__file__)))
    save()


if __name__ == "__main__":
    main()
