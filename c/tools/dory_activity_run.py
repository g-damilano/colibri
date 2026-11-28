#!/usr/bin/env python3
"""Alternating trace-free/CUPTI probes; raw records and stdout stay private."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import statistics
import subprocess
from dory_activity_analyze import analyze

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def packed_rows(activity):
    rows = set()
    for kernel in activity["top_kernels"]:
        match = re.search(r"bd_gemv_f_packed_k(?:ILi(\d+)E|<\s*(?:\(int\))?\s*(\d+))",
                          kernel["name"])
        if match:
            rows.add(int(match.group(1) or match.group(2)))
    return rows


def verify_packed_activity(activity, prefill, selection, serial="default"):
    rows = packed_rows(activity)
    if prefill and selection != "default":
        active = any(n > 1 for n in rows)
        if active != (selection == "1"):
            raise ValueError("requested packed decoder kernel not active")
    if not prefill and serial != "default" and (1 in rows) != (serial == "1"):
        raise ValueError("requested serial packed decoder kernel not active")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--collector", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--attention-fused", choices=("default", "0", "1"), default="default",
                   help="Explicit Dory attention selector; default unsets the control")
    p.add_argument("--weight-arena", choices=("default", "0", "1"), default="default")
    p.add_argument("--packed-decode", choices=("default", "0", "1"), default="default")
    p.add_argument("--serial-packed", choices=("default", "0", "1"), default="default")
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    args.scratch.mkdir(parents=True, exist_ok=False)
    cases = []
    for prefill, tokens in ((False, 8), (True, 64)):
        for repeat in range(args.repeats):
            pair = []
            for traced in (False, True):
                name = f"{'prefill' if prefill else 'decode'}-{repeat}-{int(traced)}"
                env = dict(os.environ, GQ_EXACT="1", DORY_CUDA_RESIDENT="1",
                           DORY_PREFILL_BATCH="8", DORY_CUDA_TIMING="0", COLI_CUDA_F32T="0")
                env.pop("DORY_ACTIVITY_DLL", None)
                env.pop("DORY_ACTIVITY_OUT", None)
                env.pop("COLI_CUDA_DORY_ATTN_FUSED", None)
                if args.attention_fused != "default":
                    env["COLI_CUDA_DORY_ATTN_FUSED"] = args.attention_fused
                env.pop("DORY_CUDA_WEIGHT_ARENA", None)
                if args.weight_arena != "default":
                    env["DORY_CUDA_WEIGHT_ARENA"] = args.weight_arena
                env.pop("COLI_CUDA_BD_FLOAT_PACKED", None)
                if args.packed_decode != "default":
                    env["COLI_CUDA_BD_FLOAT_PACKED"] = args.packed_decode
                env.pop("COLI_CUDA_BD_FLOAT_PACKED_DECODE", None)
                env.pop("DORY_CPU_SAMPLE_RADIX", None)  # teacher-forced profiler has no sampler
                if args.serial_packed != "default":
                    env["COLI_CUDA_BD_FLOAT_PACKED_DECODE"] = args.serial_packed
                trace = args.scratch / (name+".jsonl")
                if traced:
                    env.update(DORY_ACTIVITY_DLL=str(args.collector.resolve()), DORY_ACTIVITY_OUT=str(trace.resolve()))
                command = [str(args.engine.resolve()), str(args.model.resolve()), "4", "per_loop", "256", str(tokens)]
                if prefill:
                    command.append("--prefill")
                r = subprocess.run(command, capture_output=True, env=env, timeout=600)
                (args.scratch/(name+".stdout")).write_bytes(r.stdout)
                (args.scratch/(name+".stderr")).write_bytes(r.stderr)
                if r.returncode:
                    raise RuntimeError(f"{name} failed: inspect private stderr (exit {r.returncode})")
                qpc = json.loads(next(x for x in r.stdout.decode().splitlines() if x.startswith("{")))
                case = {"prefill": prefill, "repeat": repeat, "traced": traced, "qpc": qpc}
                if traced:
                    case["activity"] = analyze(trace)
                    verify_packed_activity(case["activity"], prefill, args.packed_decode,
                                           args.serial_packed)
                    case["private_trace_sha256"] = digest(trace)
                cases.append(case)
                pair.append(case)
            if pair[0]["qpc"]["final_logits_fnv1a64"] != pair[1]["qpc"]["final_logits_fnv1a64"]:
                raise ValueError("CUPTI changed complete final logits")
    summaries = []
    for prefill in (False, True):
        a = [c for c in cases if c["prefill"] == prefill and not c["traced"]]
        b = [c for c in cases if c["prefill"] == prefill and c["traced"]]
        summaries.append({
            "prefill": prefill,
            "trace_free_median_tok_s": statistics.median(c["qpc"]["tokens_per_second"] for c in a),
            "traced_median_tok_s": statistics.median(c["qpc"]["tokens_per_second"] for c in b),
            "kernel_active_roi_fraction_median": statistics.median(c["activity"]["kernel_active_fraction_of_roi"] for c in b),
            "kernel_count": b[0]["activity"]["kernel_count"],
            "runtime_launch_count": b[0]["activity"]["runtime_launch_count"],
            "kernel_groups_median_ms": {k: statistics.median(c["activity"]["kernel_groups"].get(k, {}).get("active_sum_ms", 0)
                                       for c in b) for k in b[0]["activity"]["kernel_groups"]},
            "runtime_launch_api_union_median_ms": statistics.median(c["activity"]["runtime_launch_union_ms"] for c in b),
            "kernel_active_union_median_ms": statistics.median(c["activity"]["kernel_active_union_ms"] for c in b),
            "roi_without_traced_kernel_median_ms": statistics.median(c["activity"]["roi_without_traced_kernel_ms"] for c in b),
        })
    result = {
        "passed": True, "cases": cases, "summary": summaries,
        "attention_fused_selection": args.attention_fused,
        "weight_arena_selection": args.weight_arena,
        "packed_decode_selection": args.packed_decode,
        "serial_packed_selection": args.serial_packed,
        "engine_sha256": digest(args.engine), "collector_sha256": digest(args.collector),
        "backend_sha256": digest(args.engine.parent/"coli_cuda.dll"),
        "model_sha256": digest(args.model), "complete_logits_preserved_bitwise": True,
        "method": "Concurrent-kernel CUPTI activity plus runtime/driver API and memcpy; ROI excludes load and one warmup; alternating trace-free/traced pairs.",
        "limitations": "Traced-process activity, not hardware DRAM bandwidth. CPU launch API elapsed time overlaps GPU work and includes tracer/driver/backpressure costs; do not add these durations or call non-kernel time pure launch overhead.",
        "source_sha256": {str(path): digest(path) for path in [
            Path("c/tools/dory_profile.c"), Path("c/tools/dory_activity.cpp"),
            Path("c/tools/dory_activity_run.py"), Path("c/tools/dory_activity_analyze.py")]},
    }
    args.out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    for s in summaries:
        print(json.dumps(s), flush=True)

if __name__ == "__main__":
    main()
