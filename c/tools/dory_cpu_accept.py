#!/usr/bin/env python3
"""Qualify CPU or CUDA logits against NVIDIA's controlled FP32 graph oracle."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from dory_compare_logits import compare
from gguf_reader import GGUFReader


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vocab", type=int, default=131072)
    parser.add_argument("--loops", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--cache", nargs="+", default=["per_loop"])
    parser.add_argument("--tokens", nargs="+", default=["1", "2", "3", "4"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true",
                        help="require native CUDA matvecs and compare GPU/CPU/reference")
    parser.add_argument("--resident", action="store_true",
                        help="qualify opt-in fully device-resident CUDA schedule")
    args = parser.parse_args()
    if args.resident and not args.cuda:
        parser.error("--resident requires --cuda")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cases = []
    with tempfile.TemporaryDirectory(prefix="dory-cpu-") as scratch:
        work = Path(scratch)
        for cache in args.cache:
            for loops in args.loops:
                native_out, reference_out = work / "native.f32", work / "reference.f32"
                cpu_out = work / "cpu.f32"
                commands = [
                    [str(args.reference.resolve()), str(args.model.resolve()),
                     str(reference_out), str(loops), cache, "--f32-weights", *args.tokens],
                    [str(args.native.resolve()), str(args.model.resolve()),
                     str(native_out), str(loops), cache, *(["--cuda"] if args.cuda else []), *args.tokens],
                ]
                labels = ["reference", "native"]
                if args.cuda:
                    commands.append([str(args.native.resolve()), str(args.model.resolve()),
                                     str(cpu_out), str(loops), cache, *args.tokens])
                    labels.append("cpu")
                backend = None
                for label, command in zip(labels, commands):
                    result = subprocess.run(command, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, timeout=600,
                                            env=dict(os.environ, GQ_EXACT="1",
                                                     DORY_CUDA_RESIDENT="1" if args.resident and label=="native" else "0"))
                    log = args.out.parent / f"{args.out.stem}-{loops}-{cache}-{label}.log"
                    log.write_bytes(result.stdout)
                    if result.returncode:
                        raise RuntimeError(f"{label} exited {result.returncode}: {log}")
                    if args.cuda and label == "native":
                        found = re.search(rb"DORY_BACKEND cuda matvecs=(\d+) tensors=(\d+) bytes=(\d+)", result.stdout)
                        if not found:
                            raise RuntimeError("native run did not prove CUDA execution")
                        backend = dict(zip(("matvecs", "tensors", "bytes"),
                                           (int(v) for v in found.groups())))
                        with GGUFReader(str(args.model)) as reader:
                            meta = reader.metadata
                            ni, nr, no = (meta["dory." + k] for k in (
                                "input_layer_count", "recurrent_layer_count", "output_layer_count"))
                            physical = list(range(ni)) + list(range(ni, ni + nr)) * loops + list(range(ni + nr, ni + nr + no))
                            pattern = meta["dory.layer_pattern"]
                            expected = len(args.tokens) * (1 + sum(3 if pattern[p] == "-" else 5 for p in physical))
                        if backend["matvecs"] != expected or not backend["tensors"] or not backend["bytes"]:
                            raise RuntimeError("CUDA operation/residency accounting mismatch")
                rows = compare(native_out, reference_out, args.vocab)
                passed = all(r["native_top"] == r["reference_top"] and
                             r["max_absolute_error"] <= .001 and
                             r["rmse"] <= .0001 and
                             r["cosine_similarity"] >= .99999999 for r in rows)
                case = {"loops": loops, "cache": cache, "passed": passed,
                        "native_logits_sha256": digest(native_out),
                        "reference_logits_sha256": digest(reference_out), "rows": rows}
                if args.cuda:
                    cpu_rows = compare(native_out, cpu_out, args.vocab)
                    case.update(backend=backend, cuda_vs_cpu=cpu_rows,
                                cpu_logits_sha256=digest(cpu_out))
                    case["passed"] = passed = passed and all(
                        r["native_top"] == r["reference_top"] and
                        r["max_absolute_error"] <= .001 and r["rmse"] <= .0001 and
                        r["cosine_similarity"] >= .99999999 for r in cpu_rows)
                cases.append(case)
                print(f"depth={loops} cache={cache}: {'PASS' if passed else 'FAIL'}, "
                      f"max_error={max(r['max_absolute_error'] for r in rows):.9g}")
    result = {
        "passed": all(c["passed"] for c in cases),
        "oracle": "NVIDIA Dory graph; GGML decodes original matrices to FP32 in RAM",
        "native_arithmetic": "original GGUF packed weights; FP32 activations and KV",
        "backend": ("CUDA resident packed weights/activations/recurrent state/attention/KV" if args.resident else
                    "CUDA matvecs; host normalization/attention/cache" if args.cuda else "CPU"),
        "not_qualified": "default NVIDIA Q8_K/BF16 activation-kernel parity",
        "limits": {"max_error": .001, "max_rmse": .0001,
                   "min_cosine": .99999999, "top1_exact": True},
        "model": {"path": str(args.model.resolve()), "sha256": digest(args.model)},
        "binaries": {name: {"path": str(path.resolve()), "sha256": digest(path)}
                     for name, path in (("native", args.native), ("reference", args.reference))},
        "tokens": args.tokens, "cases": cases,
    }
    root = Path(__file__).resolve().parents[2]
    result["source_sha256"] = {
        str(path.relative_to(root)): digest(path)
        for path in (root / "c/dory.c", root / "c/dory.h",
                     root / "c/tools/dory_reference_logits.cpp")
    }
    if args.cuda:
        result["backend_libraries"] = {
            path.name: digest(path)
            for path in args.native.parent.glob("*.dll")
        }
    if args.resident:
        for name in ("c/dory_cuda_resident.h", "c/dory_cuda_attention.cuh", "c/dory_cuda_kernels.cuh",
                     "c/cuda_chain.h", "c/cuda_chain.cu", "c/backend_cuda.cu"):
            result["source_sha256"][name] = digest(root / name)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
