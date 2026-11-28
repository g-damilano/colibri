#!/usr/bin/env python3
"""Collect selected exact matrix counters with application replay, privately.

Run GPU workloads serially. No CUPTI activity subscriber, clock locking, cache
flush, installation, or driver-policy changes. Profiled timings are diagnostic,
never a trace-free throughput claim. The selected launches are not whole-model
traffic; choose filters/skips explicitly for the workload and checkpoint.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess

METRICS = (
    "gpu__time_duration.sum", "dram__bytes_op_read.sum", "dram__bytes_op_write.sum",
    "lts__t_sectors.sum", "lts__t_sector_hit_rate.pct",
    "smsp__inst_executed.sum", "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
)
RESOURCES = (
    "launch__registers_per_thread", "launch__registers_per_thread_allocated",
    "launch__shared_mem_per_block", "launch__shared_mem_per_block_dynamic",
    "launch__shared_mem_per_block_allocated", "launch__occupancy_limit_registers",
    "launch__occupancy_limit_shared_mem", "launch__occupancy_limit_warps",
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def counter_number(text, number_format):
    if number_format == "eu":
        text = text.replace(".", "").replace(",", ".")
    else:
        text = text.replace(",", "")
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise ValueError("non-finite/negative counter")
    return value


def parse_metrics(text, number_format="en", metrics=METRICS):
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith('"ID",')), None)
    if start is None:
        raise ValueError("no counter CSV header; check kernel filter and private Nsight log")
    kernels, units = {}, {}
    for row in csv.DictReader(io.StringIO("\n".join(lines[start:]))):
        # Raw-page CSV is wide: a unit row followed by one row per launch.
        # Details-page CSV is long: one row per launch/metric.
        if not row.get("ID"):
            units = row
            continue
        if not row.get("Kernel Name"):
            continue
        key = row["ID"]
        kernel = kernels.setdefault(key, {
            "id": key, "name": row["Kernel Name"],
            "grid": row.get("Grid Size"), "block": row.get("Block Size"),
            "metrics": {}, "resources": {},
        })
        if "Metric Name" in row:
            if row["Metric Name"]:
                kernel["metrics"][row["Metric Name"]] = {
                    "value": counter_number(row["Metric Value"], number_format),
                    "unit": row["Metric Unit"],
                }
        else:
            for metric in metrics:
                if metric in row:
                    kernel["metrics"][metric] = {
                        "value": counter_number(row[metric], number_format),
                        "unit": units.get(metric),
                    }
            for metric in RESOURCES:
                if row.get(metric):
                    kernel["resources"][metric] = {
                        "value": counter_number(row[metric], number_format),
                        "unit": units.get(metric),
                    }
    if not kernels:
        raise ValueError("no kernel counter records")
    for kernel in kernels.values():
        if any(m not in kernel["metrics"] for m in metrics):
            raise ValueError("missing requested kernel counters")
    return list(kernels.values())


def application_results(text):
    return [json.loads(line) for line in text.splitlines()
            if line.startswith('{"loops":')]


def profiling_environment(static_format=False, default_format=False, input_sums="0",
                          weight_arena="default", attention_fused="default",
                          packed_decode="default", serial_packed="default"):
    env = dict(os.environ, GQ_EXACT="1", DORY_CUDA_RESIDENT="1",
               DORY_PREFILL_BATCH="8", DORY_CUDA_TIMING="0",
               COLI_CUDA_BD_FLOAT_STATIC="1" if static_format else "0", COLI_CUDA_F32T="0")
    if default_format:
        env.pop("COLI_CUDA_BD_FLOAT_STATIC", None)
    if input_sums == "default":
        env.pop("COLI_CUDA_BD_FLOAT_SUMS", None)
    else:
        env["COLI_CUDA_BD_FLOAT_SUMS"] = input_sums
    for name in ("DORY_ACTIVITY_DLL", "DORY_ACTIVITY_OUT",
                  "COLI_CUDA_BD_FLOAT_NR", "COLI_CUDA_BD_FLOAT_X"):
        env.pop(name, None)
    for name, value in (("DORY_CUDA_WEIGHT_ARENA", weight_arena),
                        ("COLI_CUDA_DORY_ATTN_FUSED", attention_fused),
                        ("COLI_CUDA_BD_FLOAT_PACKED", packed_decode),
                        ("COLI_CUDA_BD_FLOAT_PACKED_DECODE", serial_packed)):
        if value not in ("default", "0", "1"):
            raise ValueError("invalid profiling selector")
        env.pop(name, None)
        if value != "default":
            env[name] = value
    return env


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ncu", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True, help="Existing dory_profile executable")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--loops", type=int, choices=range(1, 5), default=4)
    p.add_argument("--cache", choices=("per_loop", "last_loop"), default="per_loop")
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--context", type=int, default=256)
    p.add_argument("--prefill", action="store_true")
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--static-format", action="store_true",
                           help="Enable the candidate's constant-format float decoder")
    selection.add_argument("--default-format", action="store_true",
                           help="Leave the format selector unset to verify the engine default")
    p.add_argument("--input-sums", choices=("0", "1", "decode", "prefill", "default"), default="0")
    p.add_argument("--weight-arena", choices=("default", "0", "1"), default="default")
    p.add_argument("--attention-fused", choices=("default", "0", "1"), default="default")
    p.add_argument("--packed-decode", choices=("default", "0", "1"), default="default")
    p.add_argument("--serial-packed", choices=("default", "0", "1"), default="default")
    p.add_argument("--extra-metric", action="append", default=[],
                   help="Additional explicit Nsight counter; repeat as needed")
    p.add_argument("--kernel", required=True, help="Nsight kernel filter, e.g. regex:bd_gemv_f_k")
    p.add_argument("--skip", type=int, required=True, help="Matching launches before selected ROI")
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--number-format", choices=("en", "eu"), default="en",
                   help="Nsight host locale: en=1,234.56; eu=1.234,56")
    p.add_argument("--summarize-existing", action="store_true",
                   help="Parse completed captures without repeating GPU work")
    args = p.parse_args()
    metrics = tuple(dict.fromkeys((*METRICS, *args.extra_metric)))
    if args.tokens < 1 or args.context <= args.tokens or args.skip < 0 or args.count < 1:
        p.error("invalid token/context/launch bounds")
    if not args.summarize_existing:
        args.scratch.mkdir(parents=True, exist_ok=False)
    env = profiling_environment(args.static_format, args.default_format, args.input_sums,
                                args.weight_arena, args.attention_fused, args.packed_decode,
                                args.serial_packed)
    app = [str(args.engine.resolve()), str(args.model.resolve()), str(args.loops),
           args.cache, str(args.context), str(args.tokens)]
    if args.prefill:
        app.append("--prefill")
    if not args.summarize_existing:
        baseline = subprocess.run(app, env=env, capture_output=True, check=True)
        (args.scratch / "baseline.stdout").write_bytes(baseline.stdout)
        (args.scratch / "baseline.stderr").write_bytes(baseline.stderr)
    reference = application_results((args.scratch / "baseline.stdout").read_text())[-1]
    if args.weight_arena != "default" and reference.get("gpu_weight_arena", False) != (args.weight_arena == "1"):
        raise AssertionError("requested weight arena mode not active")
    counters = args.scratch.resolve() / "counters.csv"
    options = [
        "--replay-mode", "application", "--app-replay-mode", "strict",
        "--cache-control", "none", "--clock-control", "none",
        "--pipeline-boost-state", "dynamic",
        "--kernel-name-base", "demangled", "--kernel-name", args.kernel,
        "--launch-skip", str(args.skip), "--launch-count", str(args.count),
        "--metrics", ",".join(metrics), "--csv", "--page", "raw",
        "--print-units", "base", "--log-file", str(counters),
    ]
    if not args.summarize_existing:
        profiled = subprocess.run([str(args.ncu.resolve()), *options, *app],
                                  env=env, capture_output=True)
        (args.scratch / "profile.stdout").write_bytes(profiled.stdout)
        (args.scratch / "profile.stderr").write_bytes(profiled.stderr)
        if profiled.returncode:
            raise RuntimeError(f"Nsight exit {profiled.returncode}; inspect private scratch logs")
    results = application_results((args.scratch / "profile.stdout").read_text())
    if not results or any(r["final_logits_fnv1a64"] != reference["final_logits_fnv1a64"]
                          for r in results):
        raise AssertionError("profiled application final-logit checksum mismatch/missing")
    kernels = parse_metrics(counters.read_text(encoding="utf-8-sig"), args.number_format, metrics)
    if len(kernels) != args.count:
        raise AssertionError(f"expected {args.count} selected launches, got {len(kernels)}")
    result = {
        "passed": True, "engine_sha256": digest(args.engine),
        "backend_sha256": digest(args.engine.parent / "coli_cuda.dll"),
        "ncu_sha256": digest(args.ncu), "checkpoint": args.model.name,
        "loops": args.loops, "cache": args.cache, "tokens": args.tokens,
        "context": args.context, "prefill": args.prefill, "prefill_batch": 8,
        "static_format_requested": None if args.default_format else args.static_format,
        "input_sums_requested": None if args.input_sums == "default" else args.input_sums,
        "weight_arena_requested": args.weight_arena,
        "attention_fused_requested": args.attention_fused,
        "packed_decode_requested": args.packed_decode,
        "serial_packed_requested": args.serial_packed,
        "runner_sha256": digest(Path(__file__)),
        "kernel_filter": args.kernel, "launch_skip": args.skip, "launch_count": args.count,
        "replay": "application/strict", "cache_control": "none",
        "clock_control": "none", "pipeline_boost_state": "dynamic",
        "number_format": args.number_format,
        "requested_metrics": list(metrics),
        "profiled_application_results": len(results), "baseline": reference,
        "profiled_final_logits_match": True, "kernels": kernels,
        "interpretation": "Selected kernel counters under strict application replay; caches are not flushed and clocks are not locked. Not whole-model traffic, agent latency, or production throughput. Baseline is trace-free; profiler runtime is not a throughput measurement.",
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"PASS counters: {len(kernels)} kernels; final logits match trace-free baseline")


if __name__ == "__main__":
    main()
