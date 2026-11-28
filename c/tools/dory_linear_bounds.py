#!/usr/bin/env python3
"""Nominal dense-FP32 linear-work roofline from validated profiler accounting.

No model bytes or GPU execution are needed. F32 logical weight bytes count
matrix elements once per activation row and virtual recurrence; divide by
four for elements, multiply by two for conventional multiply-add FLOPs.
This is NOT a complete inference ceiling, measured utilization or proof of
physical residency. It excludes normalization, FP64 sums, attention, gates,
unpacking, memory traffic, launches and synchronization.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def analyze(evidence, cores, boost_ghz):
    if isinstance(cores, bool) or not isinstance(cores, int) or cores < 1:
        raise ValueError("positive CUDA core count required")
    if not math.isfinite(boost_ghz) or boost_ghz <= 0:
        raise ValueError("positive finite nominal boost clock required")
    if not evidence.get("passed"):
        raise ValueError("numerical/reference-accounting qualification must pass")
    nominal_peak = cores * boost_ghz * 1e9 * 2
    shapes = {}
    for case in evidence["performance"]:
        if not case["reference"]:
            continue
        qpc = case["qpc"]
        tokens, byte_count = qpc["tokens"], qpc["logical_matrix_bytes_total"]
        if (not qpc["f32_linear_reference"] or tokens < 1 or byte_count <= 0
                or byte_count % 4 or qpc["execution"] != "resident"):
            raise ValueError("invalid F32 linear accounting")
        key = (case["prefill"], case["batch"])
        shape = (tokens, byte_count, qpc["output_projection_calls"], qpc["loops"],
                 qpc["cache"], qpc["context"])
        if key in shapes and shapes[key] != shape:
            raise ValueError("same-shape reference accounting changed between repeats")
        if qpc["output_projection_calls"] != (1 if case["prefill"] else tokens):
            raise ValueError("projection schedule differs from the qualified workload")
        shapes[key] = shape
    if not shapes:
        raise ValueError("no F32 linear accounting available")
    rows = []
    for (prefill, batch), shape in shapes.items():
        tokens, byte_count, projections, loops, cache, context = shape
        flops = byte_count // 2
        observed = [c["qpc"]["tokens_per_second"] for c in evidence["performance"]
                    if not c["reference"] and (c["prefill"], c["batch"]) == (prefill, batch)]
        if not observed or any(not math.isfinite(x) or x <= 0 for x in observed):
            raise ValueError("matching positive packed measurements required")
        rows.append(dict(prefill=prefill, batch=batch, loops=loops, cache=cache,
                         context=context, tokens=tokens, output_projections=projections,
                         conventional_dense_linear_flops=flops,
                         conventional_dense_linear_flops_per_token=flops / tokens,
                         optimistic_linear_only_seconds_at_nominal_peak=flops / nominal_peak,
                         optimistic_linear_only_tok_s_at_nominal_peak=nominal_peak * tokens / flops,
                         observed_packed_median_tok_s=statistics.median(observed)))
    return {"analysis_valid": True, "nominal_fp32_peak_flops_s": nominal_peak,
            "cuda_cores": cores, "nominal_boost_ghz": boost_ghz, "rows": rows,
            "unconstrained_gpu_reference_qualified": False,
            "diminishing_returns_established": False,
            "limitations": __doc__ + " Nominal boost is a specification, not an observed maximum clock. FMA peak assumes two conventional FLOPs per core-cycle; explicit multiply/add kernels need not attain it. This optimistic arithmetic-only scenario is not an optimal-algorithm bound. Reference timings under memory pressure are deliberately not used as a ceiling. Logical weight bytes are NOT measured DRAM traffic. No bandwidth roofline is inferred."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--cores", type=int, required=True)
    parser.add_argument("--boost-ghz", type=float, required=True)
    parser.add_argument("--hardware-source", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.evidence.read_bytes()
    result = analyze(json.loads(raw), args.cores, args.boost_ghz)
    result.update(evidence_sha256=hashlib.sha256(raw).hexdigest(),
                  hardware_source=args.hardware_source,
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in result["rows"]:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
