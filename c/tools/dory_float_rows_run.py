#!/usr/bin/env python3
"""Qualify exact row-reuse settings, then benchmark with all tracing disabled.

Oracle inputs are previous independently generated NVIDIA full-logit vectors
for the documented 15-token sequence, not another native engine's output.
Requires the archived experimental backend patch; production backends ignore
these trial knobs and must not be presented as a row/locality comparison.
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

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--harness", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--oracle-vectors", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--candidate-header", type=Path, required=True,
                   help="Exact experimental cuda_bd.cuh used to compile the candidate DLL")
    p.add_argument("--input-mode", choices=("shared","global"), default="shared")
    p.add_argument("--compare-input-modes", action="store_true",
                   help="Compare default shared/4 with cached-global/4 and cached-global/8")
    args = p.parse_args()
    header = args.candidate_header.read_text(encoding="utf-8")
    if "COLI_CUDA_BD_FLOAT_NR" not in header or (args.compare_input_modes and "COLI_CUDA_BD_FLOAT_X" not in header):
        p.error("candidate header lacks trial controls; apply the archived patch in a disposable build tree")
    args.scratch.mkdir(parents=True, exist_ok=False)
    with GGUFReader(str(args.model)) as reader:
        vocab = len(reader.metadata["tokenizer.ggml.tokens"])
    configs = [(4,"shared"),(4,"global"),(8,"global")] if args.compare_input_modes else [(r,args.input_mode) for r in (2,4,8)]
    baseline_mode = "shared" if args.compare_input_modes else args.input_mode
    result = {"passed": False, "quality": [], "performance": [], "summary": [],
              "baseline_input_mode":baseline_mode,
              "oracle_tokens": ["2"]+[str(i) for i in range(1,15)],
              "limits": {"max_error": .001, "max_rmse": .0001, "min_cosine": .99999999, "top1_exact": True}}
    def save():
        args.out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    def run(command, rows, mode, name):
        env = dict(os.environ, GQ_EXACT="1", DORY_CUDA_RESIDENT="1",
                   DORY_CUDA_TIMING="0", DORY_PREFILL_BATCH="8", COLI_CUDA_BD_FLOAT_NR=str(rows),
                   COLI_CUDA_BD_FLOAT_X=mode)
        env.pop("DORY_ACTIVITY_DLL", None)
        env.pop("DORY_ACTIVITY_OUT", None)
        r = subprocess.run(command, capture_output=True, env=env, timeout=600)
        (args.scratch/(name+".stdout")).write_bytes(r.stdout)
        (args.scratch/(name+".stderr")).write_bytes(r.stderr)
        if r.returncode:
            save()
            raise RuntimeError(f"{name} failed: inspect private stderr")
        return r
    for rows, mode in configs:
        folder = args.scratch/f"rows{rows}-{mode}"
        folder.mkdir()
        run([str(args.harness.resolve()),str(args.model.resolve()),str(folder.resolve())], rows, mode, f"quality-{rows}-{mode}")
        for cache in ("per_loop","last_loop"):
            for loops in range(1,5):
                oracle = args.oracle_vectors/f"oracle-prefill-{loops}-{cache}.f32"
                data = oracle.read_bytes()
                if len(data) != 15*vocab*4:
                    raise ValueError("oracle size/sequence mismatch")
                last = folder/"oracle-last.f32"
                last.write_bytes(data[-vocab*4:])
                native = folder/f"prefill-{loops}-{cache}.f32"
                row = compare(native,last,vocab)[0]
                passed = (row["max_absolute_error"]<=.001 and row["rmse"]<=.0001 and
                          row["cosine_similarity"]>=.99999999 and row["native_top"]==row["reference_top"])
                result["quality"].append({"configured_rows":rows,"input_mode":mode,"loops":loops,"cache":cache,
                                          "passed":passed,"row":row,"oracle_full_vectors_sha256":digest(oracle),
                                          "native_final_logits_sha256":digest(native)})
        save()
        if not all(c["passed"] for c in result["quality"]):
            raise ValueError("numerical gate failed")
        print(f"Exact row reuse {rows}/{mode}: 8 NVIDIA depth/cache and resident-state cases PASS", flush=True)
    for prefill, count in ((False,8),(True,64)):
        for repeat in range(3):
            # Rotate settings so each appears in each ordering position.
            order = configs[repeat:]+configs[:repeat]
            for rows, mode in order:
                cmd = [str(args.engine.resolve()),str(args.model.resolve()),"4","per_loop","256",str(count)]
                if prefill:
                    cmd.append("--prefill")
                r = run(cmd,rows,mode,f"perf-{int(prefill)}-{repeat}-{rows}-{mode}")
                qpc = json.loads(next(x for x in r.stdout.decode().splitlines() if x.startswith("{")))
                result["performance"].append({"configured_rows":rows,"input_mode":mode,"repeat":repeat,"prefill":prefill,"qpc":qpc})
        subset = [c for c in result["performance"] if c["prefill"]==prefill]
        baseline = statistics.median(c["qpc"]["tokens_per_second"] for c in subset if c["configured_rows"]==4 and c["input_mode"]==baseline_mode)
        for rows, mode in configs:
            current = [c for c in subset if c["configured_rows"]==rows and c["input_mode"]==mode]
            s = {"prefill":prefill,"configured_rows":rows,"input_mode":mode,
                 "median_tok_s":statistics.median(c["qpc"]["tokens_per_second"] for c in current)}
            s["ratio_to_rows4"]=s["median_tok_s"]/baseline
            result["summary"].append(s)
            print(json.dumps(s),flush=True)
        if not prefill and len({c["qpc"]["final_logits_fnv1a64"] for c in subset})!=1:
            raise ValueError("single-row decode changed with multi-row setting")
        save()
    result.update(passed=True,model_sha256=digest(args.model),engine_sha256=digest(args.engine),
                  backend_sha256=digest(args.engine.parent/"coli_cuda.dll"),
                  harness_sha256=digest(args.harness),
                  candidate_header_sha256=digest(args.candidate_header),
                  source_sha256={n:digest(Path(n)) for n in ["c/tools/dory_float_rows_run.py"]},
                  interpretation="Same candidate binary/backend, rotating-order three-repetition tests; tracing/event timing disabled. Decode single-row arithmetic must be bitwise invariant. Throughput is internal full-logit forward or short-prompt prefill, not external-reference throughput or DRAM bandwidth.")
    save()

if __name__ == "__main__":
    main()
