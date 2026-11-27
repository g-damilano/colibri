#!/usr/bin/env python3
"""Compare complete native/reference FP32 logits, never just greedy tokens."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def compare(native, reference, vocab):
    if vocab < 1:
        raise ValueError("vocab must be positive")
    if native.resolve() == reference.resolve():
        raise ValueError("native and reference files must be independent")
    if native.stat().st_size % 4 or reference.stat().st_size % 4:
        raise ValueError("partial FP32 element")
    a, b = (np.fromfile(p, dtype="<f4") for p in (native, reference))
    if not a.size or a.size != b.size or a.size % vocab:
        raise ValueError("empty, different-sized or incomplete logit vectors")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("non-finite logits")
    a, b = a.reshape(-1, vocab).astype(np.float64), b.reshape(-1, vocab).astype(np.float64)
    delta = a - b
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    if np.any(denom == 0):
        raise ValueError("zero-norm logit vector")
    rows = []
    for i in range(len(a)):
        rows.append({
            "position": i, "native_top": int(a[i].argmax()),
            "reference_top": int(b[i].argmax()),
            "max_absolute_error": float(np.max(np.abs(delta[i]))),
            "rmse": float(np.sqrt(np.mean(delta[i] ** 2))),
            "max_scaled_error": float(np.max(np.abs(delta[i]) / (1 + np.abs(b[i])))),
            "cosine_similarity": float(np.dot(a[i], b[i]) / denom[i]),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--vocab", type=int, default=131072)
    parser.add_argument("--max-error", type=float, default=0.2)
    parser.add_argument("--max-rmse", type=float, default=0.025)
    parser.add_argument("--min-cosine", type=float, default=0.99999)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.vocab < 1:
        parser.error("vocab must be positive")
    rows = compare(args.native, args.reference, args.vocab)
    passed = all(r["native_top"] == r["reference_top"] and
                 r["max_absolute_error"] <= args.max_error and
                 r["rmse"] <= args.max_rmse and
                 r["cosine_similarity"] >= args.min_cosine for r in rows)
    inputs = {}
    for label, path in (("native", args.native), ("reference", args.reference)):
        with path.open("rb") as source:
            inputs[label] = {"path": str(path.resolve()),
                             "sha256": hashlib.file_digest(source, "sha256").hexdigest()}
    result = {"passed": passed, "inputs": inputs,
              "limits": {"max_error": args.max_error, "max_rmse": args.max_rmse,
                         "min_cosine": args.min_cosine, "top1_exact": True},
              "rows": rows}
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
