#!/usr/bin/env python3
"""Qualify exact CUDA/weight-storage selectors against NVIDIA vectors, then time.

Uses a retained baseline plus fresh control/enabled candidate processes.
No reduced precision, activity tracer or event timing. Storage/attention
selectors may change layout/scheduling; complete-vector parity is mandatory.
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True, help="Unchanged dory_profile executable")
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--baseline-harness", type=Path, required=True)
    p.add_argument("--candidate-harness", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--oracle-vectors", type=Path, required=True)
    p.add_argument("--header", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--decode-tokens", type=int, default=8)
    p.add_argument("--candidate-default", action="store_true",
                   help="Qualify the candidate with the selected control unset")
    p.add_argument("--selector", choices=("COLI_CUDA_BD_FLOAT_STATIC", "COLI_CUDA_BD_FLOAT_SUMS",
                                         "COLI_CUDA_DORY_ATTN_FUSED", "DORY_CUDA_WEIGHT_ARENA",
                                         "COLI_CUDA_BD_FLOAT_PACKED"),
                   default="COLI_CUDA_BD_FLOAT_STATIC")
    p.add_argument("--candidate-value", choices=("1", "decode", "prefill"), default="1")
    args = p.parse_args()
    if args.repeats < 3 or not 1 <= args.decode_tokens < 256:
        p.error("at least three repetitions and 1..255 decode tokens required")
    if args.selector not in args.header.read_text(encoding="utf-8"):
        p.error("candidate source does not contain the trial control")
    if args.selector != "COLI_CUDA_BD_FLOAT_SUMS" and args.candidate_value != "1":
        p.error("decode/prefill selector values apply only to input-sum reuse")
    args.scratch.mkdir(parents=True, exist_ok=False)
    with GGUFReader(str(args.model)) as reader:
        vocab = len(reader.metadata["tokenizer.ggml.tokens"])
    configs = [
        ("baseline", args.baseline, args.baseline_harness, False),
        ("candidate_generic" if args.selector == "COLI_CUDA_BD_FLOAT_STATIC" else "candidate_control",
         args.candidate, args.candidate_harness, False),
        ("candidate_default" if args.candidate_default else
          "candidate_static" if args.selector == "COLI_CUDA_BD_FLOAT_STATIC" else
          "candidate_sums" if args.selector == "COLI_CUDA_BD_FLOAT_SUMS" else "candidate_enabled",
         args.candidate, args.candidate_harness, None if args.candidate_default else True),
    ]
    result = {"passed": False, "quality": [], "performance": [], "summary": [],
              "limits": {"max_error": .001, "max_rmse": .0001,
                         "min_cosine": .99999999, "exact_top1": True}}
    def save():
        args.out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    def run(command, config, name):
        env = dict(os.environ, GQ_EXACT="1", DORY_CUDA_RESIDENT="1", COLI_CUDA_F32T="0",
                   DORY_CUDA_TIMING="0", DORY_PREFILL_BATCH="8")
        for key in ("DORY_ACTIVITY_DLL", "DORY_ACTIVITY_OUT",
                    "COLI_CUDA_BD_FLOAT_NR", "COLI_CUDA_BD_FLOAT_X",
                     "COLI_CUDA_BD_FLOAT_STATIC", "COLI_CUDA_BD_FLOAT_SUMS",
                     "COLI_CUDA_DORY_ATTN_FUSED", "DORY_CUDA_WEIGHT_ARENA",
                     "COLI_CUDA_BD_FLOAT_PACKED"):
            env.pop(key, None)
        if config[3] is not None:
            env[args.selector] = args.candidate_value if config[3] else "0"
        r = subprocess.run(command, env=env, capture_output=True, timeout=600)
        (args.scratch/(name+".stdout")).write_bytes(r.stdout)
        (args.scratch/(name+".stderr")).write_bytes(r.stderr)
        if r.returncode:
            save()
            raise RuntimeError(f"{name}: exit {r.returncode}; inspect private logs")
        return r.stdout.decode("utf-8")
    # Baseline binaries/NVIDIA vectors are already qualified; repeat only the
    # newly built generic and specialized paths, not completed baseline gates.
    for config in configs[1:]:
        name, engine, harness, fixed = config
        folder = args.scratch/name
        folder.mkdir()
        run([str(harness.resolve()), str(args.model.resolve()), str(folder.resolve())],
            config, f"quality-{name}")
        for loops in range(1, 5):
            for cache in ("per_loop", "last_loop"):
                oracle = args.oracle_vectors/f"oracle-prefill-{loops}-{cache}.f32"
                data = oracle.read_bytes()
                if len(data) != 15*vocab*4:
                    raise ValueError("oracle shape/sequence mismatch")
                last = folder/"oracle-last.f32"
                last.write_bytes(data[-vocab*4:])
                native = folder/f"prefill-{loops}-{cache}.f32"
                row = compare(native, last, vocab)[0]
                passed = (row["max_absolute_error"] <= .001 and row["rmse"] <= .0001
                          and row["cosine_similarity"] >= .99999999
                          and row["native_top"] == row["reference_top"])
                result["quality"].append({
                    "mode": name, "loops": loops, "cache": cache, "passed": passed,
                    "row": row, "native_sha256": digest(native),
                    "oracle_full_vectors_sha256": digest(oracle)})
        save()
        if not all(c["passed"] for c in result["quality"]):
            raise ValueError("numerical gate failed")
        print(f"PASS {name}: eight NVIDIA and prefill/state cases", flush=True)
    for prefill, tokens in ((False, args.decode_tokens), (True, 64)):
        for repeat in range(args.repeats):
            offset = repeat % len(configs)
            for config in configs[offset:]+configs[:offset]:
                name, engine, harness, fixed = config
                command = [str(engine.resolve()), str(args.model.resolve()),
                           "4", "per_loop", "256", str(tokens)]
                if prefill:
                    command.append("--prefill")
                text = run(command, config, f"perf-{int(prefill)}-{repeat}-{name}")
                qpc = json.loads(next(line for line in text.splitlines() if line.startswith("{")))
                if args.selector == "DORY_CUDA_WEIGHT_ARENA":
                    expected = bool(config[3])  # unset arena selector defaults off
                    if qpc.get("gpu_weight_arena", False) != expected:
                        raise ValueError("requested weight arena mode not active")
                result["performance"].append(dict(mode=name, prefill=prefill, repeat=repeat, qpc=qpc))
        samples = [c for c in result["performance"] if c["prefill"] == prefill]
        if len({c["qpc"]["final_logits_fnv1a64"] for c in samples}) != 1:
            raise ValueError("benchmark complete final logits changed")
        for name, engine, harness, fixed in configs:
            row = dict(mode=name, prefill=prefill, median_tok_s=statistics.median(
                c["qpc"]["tokens_per_second"] for c in samples if c["mode"] == name))
            result["summary"].append(row)
            print(json.dumps(row), flush=True)
        save()
    result.update(passed=True, repetitions=args.repeats, decode_tokens=args.decode_tokens,
        selector=args.selector, candidate_value=args.candidate_value,
        candidate_default_selection=args.candidate_default,
        candidate_header_sha256=digest(args.header),
        binaries={name: {"engine": digest(engine),
                         "backend": digest(engine.parent/"coli_cuda.dll"),
                         "harness": digest(harness)} for name, engine, harness, fixed in configs},
        interpretation="Rotating-order trace-free repetitions per mode/workload, four loops/per_loop, batch 8. Complete final benchmark logits invariant; quality uses independently generated NVIDIA vectors. Internal synchronous full-logit forward and 64-position prefill, not external-reference throughput, agent latency or measured DRAM bandwidth.")
    save()


if __name__ == "__main__":
    main()
