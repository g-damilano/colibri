#!/usr/bin/env python3
"""Record baseline host-observed CUDA matvec costs and sampled GPU telemetry.

This is serial teacher-forced full-logit forward throughput, NOT batched prefill
or autonomous decode. Transfer counters are derived from the synchronously
copied API shapes, not CUPTI measurements; matrix bytes are logical accesses,
not measured DRAM traffic. No model quality/depth/precision is changed.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import time


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--final-logits", action="store_true",
                        help="Omit intermediate output heads; still serial prefill, not batched")
    parser.add_argument("--resident", action="store_true",
                        help="Profile the opt-in device-resident schedule")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--device-timing", action="store_true",
                        help="Diagnostic CUDA stream intervals; perturbs scheduling, not kernel-active time")
    parser.add_argument("--prefill", action="store_true", help="Use the prompt-span API, final logits only")
    parser.add_argument("--batch", type=int, default=1, help="Resident prefill scratch row capacity (1..128)")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not 1<=args.batch<=128 or (args.prefill and args.final_logits):
        parser.error("--batch must be 1..128; --prefill and --final-logits are exclusive")
    if (args.device_timing or args.batch>1) and not args.resident:
        parser.error("--device-timing and --batch >1 require --resident")
    args.scratch.mkdir(parents=True, exist_ok=False)
    smi = os.environ.get("DORY_NVIDIA_SMI", "nvidia-smi")
    hardware = subprocess.check_output([smi, "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv,noheader"], text=True).strip()
    record = {"passed": False, "source_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_commit_role": "HEAD at execution; source_sha256 identifies the tested worktree, which may include uncommitted changes",
        "engine_sha256": digest(args.engine), "cuda_backend_sha256": digest(args.engine.parent / "coli_cuda.dll"),
        "model_sha256": digest(args.model), "hardware": hardware,
        "workload": "one warmup token 1, then teacher-forced IDs (42+17*i)%vocab",
         "output_heads": "final position only" if args.final_logits or args.prefill else "every position",
         "execution": "resident" if args.resident else "matrix-offload",
         "repeats": args.repeats,
         "device_timing": args.device_timing, "prefill": args.prefill, "batch_capacity": args.batch,
         "interpretation": ("Resident matrix timing fields unavailable; chain counters measure API transfers, not CUPTI bus traffic."
                            if args.resident else "matvec_seconds includes host copy, launch and blocking result wait; non_matvec is host residual"),
         "instrumentation_limits": "GPU telemetry samples include load/warmup and other GPU users. Memory-controller utilization is not DRAM bandwidth. Transfer bytes derive from API shapes; not measured bus traffic.",
         "cases": []}
    record["source_sha256"]={p:digest(Path(p)) for p in (
        "c/dory.h","c/dory_cuda_resident.h","c/tools/dory_profile.c","c/tools/dory_profile_run.py")}
    env = dict(os.environ, GQ_EXACT="1", OMP_NUM_THREADS="8",
               DORY_CUDA_RESIDENT="1" if args.resident else "0",
               DORY_CUDA_TIMING="1" if args.device_timing else "0",DORY_PREFILL_BATCH=str(args.batch))
    configurations=[(loops,cache,repeat) for repeat in range(args.repeats)
                    for loops,cache in ((1,"per_loop"),(4,"per_loop"),(1,"last_loop"),(4,"last_loop"))]
    for loops, cache, repeat in configurations:
        name = f"loops{loops}-{cache}-repeat{repeat}"
        telemetry = args.scratch / f"{name}-gpu.csv"
        with telemetry.open("wb") as output:
            monitor = subprocess.Popen([smi,
                "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,clocks.sm,clocks.mem,power.draw",
                "--format=csv,noheader,nounits", "-lms", "250"], stdout=output, stderr=subprocess.DEVNULL)
            try:
                start = time.monotonic()
                command = [str(args.engine.resolve()), str(args.model.resolve()), str(loops),
                           cache, str(args.context), str(args.tokens)]
                if args.final_logits:
                    command.append("--final-logits")
                if args.prefill:
                    command.append("--prefill")
                result = subprocess.run(command, env=env,
                    capture_output=True, timeout=1800)
                elapsed = time.monotonic() - start
            finally:
                monitor.terminate()
                monitor.wait(timeout=15)
        (args.scratch / f"{name}.stdout").write_bytes(result.stdout)
        (args.scratch / f"{name}.stderr").write_bytes(result.stderr)
        if result.returncode:
            raise RuntimeError(f"Profiler failed in {name}, exit={result.returncode}; inspect private logs")
        line = next(line for line in result.stdout.decode().splitlines() if line.startswith("{"))
        case = json.loads(line)
        case["repeat"]=repeat
        samples = []
        for row in csv.reader(io.StringIO(telemetry.read_text())):
            if len(row) != 7:
                continue
            try:
                samples.append([float(x.strip()) for x in row[1:]])
            except ValueError:
                pass
        case["process_wall_seconds"] = elapsed
        case["telemetry_samples"] = len(samples)
        if samples:
            case["sampled_gpu_util_mean_percent"] = sum(x[0] for x in samples) / len(samples)
            case["sampled_gpu_util_max_percent"] = max(x[0] for x in samples)
            case["sampled_memory_controller_util_mean_percent"] = sum(x[1] for x in samples) / len(samples)
            case["sampled_vram_peak_mib"] = max(x[2] for x in samples)
        case["matvec_time_fraction"] = None if args.resident else case["matvec_seconds"] / case["forward_seconds"]
        case["logical_matrix_gb_per_second"] = (
            case.get("logical_matrix_bytes_total", case["logical_matrix_bytes_per_token"] * case["tokens"])
            / case["forward_seconds"] / 1e9)
        record["cases"].append(case)
        args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(case), flush=True)
    record["passed"] = True
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
