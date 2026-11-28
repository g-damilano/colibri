#!/usr/bin/env python3
"""Run the configured Python regression with private logs and public summary.

Uses an existing compiler without installing tools or changing global PATH.
This is the Python regression, not a replacement for native GPU/HTTP gates.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.cc.is_file():
        parser.error("existing native compiler required")
    args.scratch.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONUTF8="1", CC=str(args.cc.resolve()),
               PATH=str(args.cc.resolve().parent) + os.pathsep + os.environ.get("PATH", ""))
    cleared = ("GQ_EXACT", "DORY_CUDA_RESIDENT", "DORY_ACTIVITY_DLL",
                "DORY_ACTIVITY_OUT", "COLI_CUDA_DORY_ATTN_FUSED",
                "DORY_CUDA_WEIGHT_ARENA", "COLI_CUDA_F32T",
                "COLI_CUDA_BD_FLOAT_STATIC", "COLI_CUDA_BD_FLOAT_SUMS",
                "COLI_CUDA_BD_FLOAT_PACKED", "COLI_CUDA_BD_FLOAT_PACKED_DECODE",
                "DORY_CPU_SAMPLE_RADIX")
    for key in cleared:
        env.pop(key, None)
    start = time.perf_counter()
    process = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"],
                             cwd=Path(__file__).resolve().parents[1], env=env,
                             capture_output=True, timeout=3600)
    elapsed = time.perf_counter() - start
    for name, data in (("stdout", process.stdout), ("stderr", process.stderr)):
        (args.scratch / ("regression." + name)).write_bytes(data)
    text = process.stdout.decode("utf-8", errors="replace")
    result = dict(passed=process.returncode == 0, exit_code=process.returncode,
                  command="python -m pytest tests -q", working_directory="c",
                  python_version=sys.version, elapsed_seconds=elapsed,
                  environment=dict(PYTHONUTF8="1",
                                   CC="supplied existing compiler; bin prepended to process-local PATH",
                                   cleared_in_child=list(cleared)),
                  private_stdout_sha256=hashlib.sha256(process.stdout).hexdigest(),
                  private_stderr_sha256=hashlib.sha256(process.stderr).hexdigest(),
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  limitations="Configured Windows Python regression; skips/warnings remain explicit. Native CUDA, independent logits, HTTP/cache and upstream/Linux gates are separate.")
    for key, pattern in (("tests_passed", r"(\d+) passed"),
                         ("tests_skipped", r"(\d+) skipped"),
                         ("warnings", r"(\d+) warnings"),
                         ("subtests_passed", r"(\d+) subtests passed")):
        matches = re.findall(pattern, text)
        if matches:
            result[key] = int(matches[-1])
    if process.returncode == 0 and not result.get("tests_passed"):
        result["passed"] = False
        result["summary_missing"] = True
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    if not result["passed"]:
        print(text[-6000:], process.stderr.decode(errors="replace")[-2000:], flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
