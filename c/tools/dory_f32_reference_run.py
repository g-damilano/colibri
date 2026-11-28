#!/usr/bin/env python3
"""Validate a precision-matched resident F32-linear GPU reference before timing.

Shares Dory scheduling/normalization with the packed engine; uses independent
existing F32 matrix primitives. This is not an external end-to-end reference or
an optimal GPU ceiling. Reduction order differs: require full-vector numerical
gates, never infer parity from matching top-1 alone.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
from dory_compare_logits import compare
from gguf_reader import GGUFReader


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def passed(rows):
    return all(r["max_absolute_error"] <= .001 and r["rmse"] <= .0001
               and r["cosine_similarity"] >= .99999999
               and r["native_top"] == r["reference_top"] for r in rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--oracle-vectors", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batches", default="8,16,64")
    p.add_argument("--repeats", type=int, default=6)
    args = p.parse_args()
    batches = list(dict.fromkeys(int(x) for x in args.batches.split(",")))
    if not batches or any(b < 1 or b > 128 for b in batches) or args.repeats < 2 or args.repeats % 2:
        p.error("batch range 1..128; positive even repeat count required")
    args.scratch.mkdir(parents=True, exist_ok=False)
    with GGUFReader(str(args.model)) as model:
        vocab = len(model.metadata["tokenizer.ggml.tokens"])
    result = {
        "passed": False, "quality": [], "performance": [], "paired_comparisons": [],
        "summary": [], "batches": batches, "repetitions": args.repeats,
        "engine_sha256": digest(args.engine),
        "backend_sha256": digest(args.engine.parent / "coli_cuda.dll"),
        "limits": {"max_absolute_error": .001, "max_rmse": .0001,
                   "min_cosine": .99999999, "exact_top1": True},
        "precision": "F32 linear weights, activations and KV; original exact embedding decode; unchanged resident FP64 normalization/softmax sums. COLI_CUDA_F32T=0. Different matrix reduction trees, not bitwise equivalence.",
    }

    def save():
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    def run(name, loops, cache, batch, reference, tokens, prefill, quality=False):
        env = dict(os.environ, GQ_EXACT="1", DORY_CUDA_RESIDENT="1",
                   DORY_PREFILL_BATCH=str(batch), DORY_CUDA_TIMING="0",
                   COLI_CUDA_F32T="0")
        for key in ("DORY_ACTIVITY_DLL", "DORY_ACTIVITY_OUT",
                    "COLI_CUDA_BD_FLOAT_STATIC", "COLI_CUDA_BD_FLOAT_SUMS"):
            env.pop(key, None)
        logits = args.scratch / (name + ".f32")
        cmd = [str(args.engine.resolve()), str(args.model.resolve()), str(loops),
               cache, "256", str(tokens)]
        if prefill:
            cmd.append("--prefill")
        if reference:
            cmd.append("--f32-linear")
        if quality:
            cmd += ["--warmup-id", "2", "--token-start", "1", "--token-step", "1"]
        cmd += ["--logits-out" if quality else "--last-logits-out", str(logits.resolve())]
        r = subprocess.run(cmd, env=env, capture_output=True, timeout=900)
        (args.scratch / (name + ".stdout")).write_bytes(r.stdout)
        (args.scratch / (name + ".stderr")).write_bytes(r.stderr)
        if r.returncode:
            result["failed_case"] = {"name": name, "exit_code": r.returncode,
                                     "private_stderr_sha256": digest(args.scratch / (name + ".stderr"))}
            save()
            raise RuntimeError(f"{name}: exit {r.returncode}; inspect private logs, no depth/context fallback")
        qpc = json.loads(next(s for s in r.stdout.decode().splitlines() if s.startswith("{")))
        if qpc["execution"] != "resident" or qpc["activation_h2d_bytes"] != 0:
            raise AssertionError("not the required transfer-free resident schedule")
        if qpc["output_projection_calls"] != (1 if prefill else tokens):
            raise AssertionError("output projection count changed")
        if qpc["f32_linear_reference"] != reference:
            raise AssertionError("reference mode not active as requested")
        if reference:
            if qpc["gpu_tensor_bytes"] != qpc["reference_linear_bytes"] + qpc["reference_embedding_bytes"]:
                raise AssertionError("unexpected weight representation/duplicate GPU copy")
            if qpc["device_kv_bytes"] != qpc["reference_kv_bytes"]:
                raise AssertionError("reference KV budget mismatch")
        return qpc, logits

    # Full 15 teacher-forcing positions plus batch-8 final-position checks.
    # A larger batch exercises the strict F32 GEMM path, not just GEMV.
    for batch in (8, 16):
        for cache in (("per_loop", "last_loop") if batch == 8 else ("per_loop",)):
            for loops in range(1, 5):
                oracle = args.oracle_vectors / f"oracle-prefill-{loops}-{cache}.f32"
                data = oracle.read_bytes()
                if len(data) != 15 * vocab * 4:
                    raise ValueError("oracle teacher-forcing geometry mismatch")
                last = args.scratch / f"oracle-last-{loops}-{cache}.f32"
                last.write_bytes(data[-vocab * 4:])
                for reference in (False, True):
                    for prefill in ((False, True) if batch == 8 else (True,)):
                        name = f"quality-{batch}-{loops}-{cache}-{int(reference)}-{int(prefill)}"
                        qpc, logits = run(name, loops, cache, batch, reference, 14, prefill, True)
                        rows = compare(logits, last if prefill else oracle, vocab)
                        row = dict(name=name, reference=reference, batch=batch, loops=loops, cache=cache,
                                   prefill=prefill, passed=passed(rows), rows=rows, qpc=qpc,
                                   oracle_sha256=digest(oracle), logits_sha256=digest(logits))
                        result["quality"].append(row)
                        save()
                        if not row["passed"]:
                            raise ValueError("independent NVIDIA numerical gate failed")
                print(f"PASS NVIDIA depth={loops} cache={cache} batch={batch}", flush=True)

    # No file I/O between timed decode steps: only final logits are saved after
    # the ROI. Each same-shape packed/reference pair gets a full-vector check.
    workloads = [(False, 8, 32)] + [(True, b, 64) for b in batches]
    for prefill, batch, tokens in workloads:
        for repeat in range(args.repeats):
            pair = {}
            for reference in ((False, True) if repeat % 2 == 0 else (True, False)):
                name = f"perf-{int(prefill)}-{batch}-{repeat}-{int(reference)}"
                qpc, logits = run(name, 4, "per_loop", batch, reference, tokens, prefill)
                pair[reference] = logits
                result["performance"].append(dict(reference=reference, batch=batch, prefill=prefill,
                                                  repeat=repeat, qpc=qpc, logits_sha256=digest(logits)))
            rows = compare(pair[False], pair[True], vocab)
            result["paired_comparisons"].append(dict(prefill=prefill, batch=batch, repeat=repeat,
                                                    passed=passed(rows), rows=rows))
            save()
            if not passed(rows):
                raise ValueError("timed shape packed/reference numerical gate failed")
        for reference in (False, True):
            samples = [r["qpc"]["tokens_per_second"] for r in result["performance"]
                       if (r["prefill"], r["batch"], r["reference"]) == (prefill, batch, reference)]
            summary = dict(prefill=prefill, batch=batch, reference=reference,
                           median_tok_s=statistics.median(samples))
            result["summary"].append(summary)
            print(json.dumps(summary), flush=True)
        save()
    reference_runs = [r["qpc"] for r in result["performance"] if r["reference"]]
    memory_pressure = any(q["reference_free_after_warmup_bytes"] == 0
                          or q["reference_free_after_roi_bytes"] == 0 for q in reference_runs)
    result.update(passed=True, memory_pressure_observed=memory_pressure,
        unconstrained_residency_qualified=False, model_sha256=digest(args.model),
        source_sha256={str(path): digest(path) for path in [
            Path("c/tools/dory_profile.c"), Path("c/tools/dory_f32_reference.h"),
            Path("c/tools/dory_f32_reference_run.py")]},
        interpretation="Same executable/backend, alternating packed/reference mode order with identical tokens/depth/cache/capacity. All selected shapes pass complete-vector limits. No tracing/device timing or reduced-precision tensor-core path. Reference load/dequantization included in load_seconds but outside warm forward ROI. Memory free snapshots are observations, not peak or device-wide ownership proof. Zero free VRAM marks memory pressure: admission headroom does not prove physical residency or exclude WDDM paging. This is a shared-schedule independent-linear-primitive reference, not an external model implementation, unconstrained GPU baseline or hardware ceiling.")
    save()
    print("PASS precision-matched resident GPU linear reference and paired benchmarks", flush=True)


if __name__ == "__main__":
    main()
