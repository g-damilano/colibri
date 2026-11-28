#!/usr/bin/env python3
"""Extract scope-bound Amdahl scenarios from existing Dory traces; no GPU work."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def throughput_change(fraction, speedup):
    """Conditional serial-time model, not a measured end-to-end speedup."""
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction must be finite and in [0,1]")
    if not math.isfinite(speedup) or speedup < 1:
        raise ValueError("speedup must be finite and at least one")
    return 100 * (1 / (1 - fraction + fraction / speedup) - 1)


def extract(document):
    if not document.get("passed") or not document.get("complete_logits_preserved_bitwise"):
        raise ValueError("unqualified trace receipt")
    result = []
    for prefill in (False, True):
        rows = [r for r in document["cases"] if r["prefill"] == prefill]
        traced = [r for r in rows if r["traced"]]
        plain = [r for r in rows if not r["traced"]]
        if not traced or not plain:
            raise ValueError("traced and untraced controls required")
        signatures = {
            (r["qpc"]["loops"], r["qpc"]["cache"], r["qpc"]["context"],
             r["qpc"]["tokens"], r["qpc"]["final_logits_fnv1a64"])
            for r in rows
        }
        if len(signatures) != 1:
            raise ValueError("workload or output identity differs within block")
        fractions, q5_fractions, active, uncovered = [], [], [], []
        kernel_shares = []
        for row in traced:
            a = row["activity"]
            roi = a["roi_ms"]
            if not math.isfinite(roi) or roi <= 0:
                raise ValueError("invalid ROI")
            union = a["kernel_active_union_ms"]
            summed = a["kernel_duration_sum_ms"]
            # Only this single-stream trace supports placing group sums over ROI.
            if not 0 < union <= roi or not math.isclose(union, summed, rel_tol=1e-6):
                raise ValueError("overlapping/invalid kernel sums cannot be a serial budget")
            group_total = sum(g["active_sum_ms"] for g in a["kernel_groups"].values())
            if not math.isclose(group_total, summed, rel_tol=1e-6):
                raise ValueError("incomplete kernel classification")
            matrix = a["kernel_groups"]["matrix"]["active_sum_ms"]
            matrix_entries = [k for k in a["top_kernels"] if "bd_gemv_f_" in k["name"]]
            if (sum(k["count"] for k in matrix_entries) !=
                    a["kernel_groups"]["matrix"]["count"] or
                    not math.isclose(sum(k["active_sum_ms"] for k in matrix_entries),
                                     matrix, rel_tol=1e-6)):
                raise ValueError("incomplete per-kernel matrix coverage")
            q5 = sum(k["active_sum_ms"] for k in matrix_entries
                     if "bd_gemv_f_packed_k" in k["name"] and "Li113E" in k["name"])
            if not 0 < q5 <= matrix <= summed:
                raise ValueError("invalid matrix subset")
            fractions.append(matrix / roi)
            q5_fractions.append(q5 / roi)
            kernel_shares.append(matrix / summed)
            active.append(union / roi)
            uncovered.append((roi - union) / roi)
        f = statistics.median(fractions)
        q = statistics.median(q5_fractions)
        result.append({
            "block": "prefill" if prefill else "decode",
            "scope": dict(zip(("loops", "cache", "context", "tokens", "logits_hash"),
                              next(iter(signatures)))),
            "traced_runs": len(traced), "untraced_runs": len(plain),
            "matrix_fraction_of_kernel_sum": statistics.median(kernel_shares),
            "matrix_fraction_of_traced_roi": f,
            "packed_q5_fraction_of_traced_roi": q,
            "kernel_union_fraction_of_traced_roi": statistics.median(active),
            "uncovered_roi_fraction_not_removable_host_budget": statistics.median(uncovered),
            "traced_to_untraced_forward_ratio":
                statistics.median(r["qpc"]["forward_seconds"] for r in traced) /
                statistics.median(r["qpc"]["forward_seconds"] for r in plain),
            "conditional_throughput_change_percent": {
                "all_matrix_10_percent_faster": throughput_change(f, 1.1),
                "all_matrix_20_percent_faster": throughput_change(f, 1.2),
                "packed_q5_10_percent_faster": throughput_change(q, 1.1),
                "packed_q5_20_percent_faster": throughput_change(q, 1.2),
            },
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = args.receipt.read_bytes()
    document = json.loads(data)
    result = {
        "schema": "dory-frontier-scenarios/v1",
        "passed": True,
        "source_receipt": args.receipt.name,
        "source_lf_sha256": hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest(),
        "extractor_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(
            b"\r\n", b"\n")).hexdigest(),
        "model_sha256": document["model_sha256"],
        "engine_sha256": document["engine_sha256"],
        "backend_sha256": document["backend_sha256"],
        "blocks": extract(document),
        "limits": [
            "Historical short-context trace, not current installed HTTP workload.",
            "Amdahl scenarios assume serial contribution unchanged except target.",
            "Traced overhead and concurrency prevent treating these as predictions or ceilings.",
            "Group budgets overlap subsets; never add matrix and packed-Q5 scenarios.",
            "No hardware roofline, recipient gain or transfer search saving measured.",
        ],
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
