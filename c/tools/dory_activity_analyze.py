#!/usr/bin/env python3
"""Summarize private CUPTI JSONL without publishing raw traces or addresses."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

def union_ns(intervals):
    total = 0
    end = None
    for a, b in sorted(intervals):
        if b < a:
            raise ValueError("reversed interval")
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total

def category(name):
    if any(x in name for x in ("bd_gemv", "quant_matmul", "f32_gemm", "f32_gemv", "f32_few", "tcg_", "hcm_")):
        return "matrix"
    if ("dory_scores" in name or "dory_softmax" in name or "dory_values" in name
            or "dory_attention_fused" in name):
        return "attention"
    if "residual" in name:
        return "residual"
    if "norm" in name:
        return "normalization"
    if "rope" in name:
        return "rope"
    if "embedding" in name:
        return "embedding"
    if "point" in name or "cc_ew" in name:
        return "pointwise"
    if "copy" in name or "regions" in name:
        return "copy"
    return "other"

def analyze(path):
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    begin = [r for r in rows if r["type"] == "begin"]
    end = [r for r in rows if r["type"] == "end"]
    if len(begin) != 1 or len(end) != 1 or end[0]["dropped"] or end[0]["errors"]:
        raise ValueError("missing ROI markers, dropped records or CUPTI errors")
    start, stop = begin[0]["timestamp"], end[0]["timestamp"]
    if start >= stop:
        raise ValueError("invalid ROI")
    def interval(r):
        if not r["start"] or r["end"] < r["start"]:
            raise ValueError("unknown/reversed activity timestamp")
        return max(start, r["start"]), min(stop, r["end"])
    def records(kind):
        found = [r for r in rows if r["type"] == kind]
        if any(not r["start"] or r["end"] < r["start"] for r in found):
            raise ValueError("unknown/reversed activity timestamp")
        return [r for r in found if r["end"] > start and r["start"] < stop]
    kernels, runtime, driver, copies = (records(k) for k in ("kernel", "runtime", "driver", "memcpy"))
    if not kernels:
        raise ValueError("no kernel activities")
    kernel_intervals = [interval(r) for r in kernels]
    active = union_ns(kernel_intervals)
    launch = [r for r in runtime if "Launch" in r["name"]]
    groups, names = defaultdict(list), defaultdict(list)
    resources = defaultdict(list)
    for r in kernels:
        a, b = interval(r)
        groups[category(r["name"])].append(b-a)
        names[r["name"]].append(b-a)
        resources[r["name"]].append(r)
    total = sum(sum(v) for v in groups.values())
    roins = stop - start
    return {
        "passed": True, "roi_ms": roins/1e6, "kernel_count": len(kernels),
        "kernel_active_union_ms": active/1e6, "kernel_duration_sum_ms": total/1e6,
        "kernel_active_fraction_of_roi": active/roins,
        "roi_without_traced_kernel_ms": (roins-active)/1e6,
        "runtime_api_count": len(runtime),
        "runtime_api_union_ms": union_ns([interval(r) for r in runtime])/1e6,
        "runtime_launch_count": len(launch),
        "runtime_launch_union_ms": union_ns([interval(r) for r in launch])/1e6,
        "runtime_launch_median_us": statistics.median(r["end"]-r["start"] for r in launch)/1e3 if launch else None,
        "driver_api_count": len(driver),
        "driver_api_union_ms": union_ns([interval(r) for r in driver])/1e6,
        "memcpy_bytes": sum(r["bytes"] for r in copies),
        "memcpy_active_union_ms": union_ns([interval(r) for r in copies])/1e6,
        "kernel_groups": {k: {"count": len(v), "active_sum_ms": sum(v)/1e6,
                             "percent_kernel_duration_sum": 100*sum(v)/total} for k, v in sorted(groups.items())},
        "top_kernels": [{"name": k, "count": len(v), "active_sum_ms": sum(v)/1e6,
                         "median_us": statistics.median(v)/1e3,
                         "max_registers_per_thread": max((r["registers"] for r in resources[k] if "registers" in r), default=None),
                         "max_dynamic_shared_bytes": max((r["dynamic_shared"] for r in resources[k] if "dynamic_shared" in r), default=None),
                         "max_local_bytes_per_thread": max((r["local_bytes_per_thread"] for r in resources[k] if "local_bytes_per_thread" in r), default=None)}
                        for k, v in sorted(names.items(), key=lambda x: sum(x[1]), reverse=True)[:12]],
        "dropped_records": end[0]["dropped"], "collector_errors": end[0]["errors"],
        "limitations": ("Traced-process kernel execution intervals, not device-wide utilization or DRAM bandwidth. "
                        "Runtime API time includes nested driver work/backpressure and tracer overhead; driver/runtime "
                        "and CPU/GPU intervals overlap and must not be added. Non-kernel ROI includes transfers, "
                        "host scheduling/waits and trace effects, not exclusively launch cost. Trace-free runs "
                        "are required for throughput claims."),
    }

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = analyze(args.trace)
    args.out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
