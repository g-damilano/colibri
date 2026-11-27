#!/usr/bin/env python3
"""Run state isolation and reset gates with an independent generated fixture."""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from make_tiny_dory import tiny_dory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="dory-state-") as scratch:
        model = Path(scratch) / "tiny.gguf"
        tiny_dory(model)
        command = [str(args.harness.resolve()), str(model)]
        if args.cuda:
            command.append("--cuda")
        result = subprocess.run(command, capture_output=True, text=True, timeout=120,
                                env=dict(os.environ, GQ_EXACT="1"))
        print(result.stdout, end="")
        if result.returncode or result.stdout.count("=PASS") != 8:
            raise RuntimeError(f"state harness failed ({result.returncode}): {result.stderr}")
        evidence = {
            "passed": True, "backend": "CUDA matvec" if args.cuda else "CPU",
            "cases": 8, "output": result.stdout,
            "fixture_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "harness_sha256": hashlib.sha256(args.harness.read_bytes()).hexdigest(),
        }
        if args.out:
            args.out.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
