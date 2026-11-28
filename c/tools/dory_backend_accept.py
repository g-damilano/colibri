#!/usr/bin/env python3
"""Serial API/cache/CUPTI acceptance against private Dory backend artifacts.

Reuses existing qualified host harnesses and acceptance programs. No installed
engine, registration or model files are changed. Raw child output stays private.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--collector", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--attention-fused", choices=("default", "0", "1"), default="default")
    parser.add_argument("--weight-arena", choices=("default", "0", "1"), default="default")
    parser.add_argument("--packed-decode", choices=("default", "0", "1"), default="default")
    parser.add_argument("--serial-packed", choices=("default", "0", "1"), default="default")
    parser.add_argument("--cpu-radix", choices=("default", "0", "1"), default="default")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=False)
    args.engine_dir = args.engine_dir.resolve()
    tools = Path(__file__).resolve().parent
    env = dict(os.environ, PYTHONUTF8="1", GQ_EXACT="1", DORY_CUDA_RESIDENT="1",
               DORY_PREFILL_BATCH="8", DORY_CUDA_TIMING="0", COLI_CUDA_F32T="0")
    for key in ("DORY_ACTIVITY_DLL", "DORY_ACTIVITY_OUT", "COLI_CUDA_DORY_ATTN_FUSED",
                "COLI_CUDA_BD_FLOAT_STATIC", "COLI_CUDA_BD_FLOAT_SUMS", "DORY_CUDA_WEIGHT_ARENA",
                "COLI_CUDA_BD_FLOAT_PACKED", "COLI_CUDA_BD_FLOAT_PACKED_DECODE",
                "DORY_CPU_SAMPLE_RADIX"):
        env.pop(key, None)
    if args.attention_fused != "default":
        env["COLI_CUDA_DORY_ATTN_FUSED"] = args.attention_fused
    if args.weight_arena != "default":
        env["DORY_CUDA_WEIGHT_ARENA"] = args.weight_arena
    if args.packed_decode != "default":
        env["COLI_CUDA_BD_FLOAT_PACKED"] = args.packed_decode
    if args.serial_packed != "default":
        env["COLI_CUDA_BD_FLOAT_PACKED_DECODE"] = args.serial_packed
    if args.cpu_radix != "default":
        env["DORY_CPU_SAMPLE_RADIX"] = args.cpu_radix
    result = {"passed": False, "tasks": [], "attention_fused_selection": args.attention_fused,
              "weight_arena_selection": args.weight_arena,
              "packed_decode_selection": args.packed_decode,
              "serial_packed_selection": args.serial_packed,
              "cpu_radix_selection": args.cpu_radix,
              "artifact_sha256": {name: digest(args.engine_dir / name) for name in
                                   ("coli_cuda.dll", "dory_final.exe", "prefix_cuda_final.exe",
                                    "dory_activity_profile.exe")},
              "method": "Serial child processes, reused API/serve/prefix/CUPTI gates; no simultaneous GPU benchmark. Private test server processes are temporary and owned by their acceptance programs."}

    def save():
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    def run(name, command, evidence=None, prefix_count=None):
        process = subprocess.run([str(x) for x in command], env=env,
                                 capture_output=True, timeout=1800)
        (args.scratch / (name + ".stdout")).write_bytes(process.stdout)
        (args.scratch / (name + ".stderr")).write_bytes(process.stderr)
        task = {"name": name, "exit_code": process.returncode,
                "private_stdout_sha256": hashlib.sha256(process.stdout).hexdigest(),
                "private_stderr_sha256": hashlib.sha256(process.stderr).hexdigest()}
        result["tasks"].append(task)
        save()
        if process.returncode:
            raise RuntimeError(f"{name}: inspect private logs; no fallback")
        if evidence:
            data = json.loads(evidence.read_text(encoding="utf-8"))
            if not data["passed"]:
                raise ValueError(name + " evidence failed")
            task["evidence"] = evidence.name
        if prefix_count is not None:
            count = len(re.findall(r"PASS prefix loops=\d+ cache=\w+ cuda=1 ",
                                   process.stdout.decode(errors="replace")))
            if count != prefix_count:
                raise ValueError(name + " missing prefix cases")
            task["prefix_cases_passed"] = count
        save()
        print("PASS " + name, flush=True)

    save()
    for cache in ("per_loop", "last_loop"):
        for kind in ("serve", "api"):
            name = f"{kind}-{cache}"
            evidence = args.out.with_name(args.out.stem + "-" + name + ".json")
            command = [sys.executable, tools / f"dory_{kind}_accept.py", "--engine",
                       args.engine_dir / "dory_final.exe", "--model", args.snapshot.resolve(),
                       "--out", evidence.resolve(), "--cuda", "--resident", "--batch", "8",
                       "--loops", "4", "--prefix-reuse", "--cache", cache]
            if kind == "api" and cache == "per_loop":
                command.append("--qualify-tools")
            run(name, command, evidence)
    for long_window in (False, True):
        command = [args.engine_dir / "prefix_cuda_final.exe", args.model.resolve(), "--cuda"]
        if long_window:
            command.append("--long-window")
        run("prefix-wrapped" if long_window else "prefix-short", command,
            prefix_count=2 if long_window else 8)
    evidence = args.out.with_name(args.out.stem + "-cupti.json")
    run("actual-kernels", [sys.executable, tools / "dory_activity_run.py",
                           "--engine", args.engine_dir / "dory_activity_profile.exe",
                           "--collector", args.collector.resolve(), "--model", args.model.resolve(),
                           "--scratch", args.scratch / "cupti", "--out", evidence.resolve(),
                           "--attention-fused", args.attention_fused,
                           "--weight-arena", args.weight_arena,
                           "--packed-decode", args.packed_decode,
                           "--serial-packed", args.serial_packed, "--repeats", "3"], evidence)
    result.update(passed=True, runner_sha256=digest(Path(__file__)))
    save()


if __name__ == "__main__":
    main()
