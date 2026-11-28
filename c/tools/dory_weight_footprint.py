#!/usr/bin/env python3
"""Read-only weight-index allocation diagnostic against a checksum-qualified model.

Uses the existing backend allocator probes and one temporary empty arena.
Never expands, uploads, rewrites or copies model weights. Probe sums are
estimates, not proof of simultaneous physical residency or a speed ceiling.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
from gguf_reader import GGUFReader


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def storage_requests(tensors):
    matrices = [t for t in tensors if len(t["dims"]) == 2]
    embeddings = [t for t in matrices if t["name"] == "token_embd.weight"]
    if len(embeddings) != 1:
        raise ValueError("one canonical Dory embedding required")
    requests = {"packed": Counter(), "f32_individual": Counter()}
    linear_bytes = 0
    embedding_bytes = 0
    for tensor in matrices:
        width, rows = tensor["dims"]
        raw = tensor["nbytes"]
        if min(width, rows, raw) < 1 or raw % rows:
            raise ValueError("invalid matrix row storage")
        packed = ((raw // rows + 3) // 4 * 4) * rows
        expanded = width * rows * 4
        requests["packed"][packed] += 1
        if tensor["name"] == "token_embd.weight":
            embedding_bytes = packed
            requests["f32_individual"][packed] += 1
        else:
            linear_bytes += expanded
            requests["f32_individual"][expanded] += 1
    if not linear_bytes:
        raise ValueError("no linear matrices")
    return requests, dict(matrix_tensors=len(matrices), linear_bytes=linear_bytes,
                          embedding_bytes=embedding_bytes)


def probe_samples(size, budget, minimum, maximum):
    if min(size, budget, minimum) < 1 or maximum < minimum:
        raise ValueError("invalid probe geometry")
    return max(minimum, min(maximum, budget // size))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-validation", type=Path, required=True)
    parser.add_argument("--backend", type=Path, required=True)
    parser.add_argument("--backend-validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model_evidence = json.loads(args.model_validation.read_text())
    backend_evidence = json.loads(args.backend_validation.read_text())
    if not model_evidence["passed"] or not backend_evidence["passed"]:
        raise ValueError("previous numerical/backend qualification required")
    model_sha = digest(args.model)
    if model_sha != model_evidence["model_sha256"]:
        raise ValueError("model checksum differs from qualification")
    backend_sha = digest(args.backend)
    if backend_sha != backend_evidence["backend_sha256"]:
        raise ValueError("backend checksum differs from qualification")
    source_path = Path(__file__).resolve().parents[1] / "backend_cuda.cu"
    if digest(source_path) != backend_evidence["source_sha256"]["c/backend_cuda.cu"]:
        raise ValueError("allocator source differs from the qualified backend")
    source = source_path.read_text()
    # Derive probe limits from the exact checksum-pinned implementation rather
    # than assuming a future backend uses the same transient allocation policy.
    budget_match = re.search(r"COLI_CUDA_FOOTPRINT_PROBE_BYTES\s+\((\d+)u\s*<<\s*(\d+)\)", source)
    maximum_match = re.search(r"#define COLI_CUDA_FOOTPRINT_PROBE_MAX\s+(\d+)", source)
    body = source.split('extern "C" size_t coli_cuda_alloc_footprint(', 1)[1]
    minimum_match = re.search(r"if \(want < (\d+)\) want = \1;", body)
    if not all((budget_match, maximum_match, minimum_match)):
        raise ValueError("unrecognized allocator probe policy")
    budget = int(budget_match[1]) << int(budget_match[2])
    minimum, maximum = int(minimum_match[1]), int(maximum_match[1])
    with GGUFReader(str(args.model)) as model:
        if model.metadata["general.architecture"] != "dory":
            raise ValueError("canonical Dory metadata required")
        requests, plan = storage_requests(model.tensors)
    reference = next(c["qpc"] for c in model_evidence["performance"] if c["reference"])
    if (plan["linear_bytes"] != reference["reference_linear_bytes"]
            or plan["embedding_bytes"] != reference["reference_embedding_bytes"]
            or plan["matrix_tensors"] != reference["gpu_tensor_count"]):
        raise ValueError("tensor-index plan differs from validated native accounting")
    result = dict(passed=False, model_sha256=model_sha, backend_sha256=backend_sha,
                  plan=plan, probe_limits=dict(bytes=budget, minimum=minimum, maximum=maximum),
                  probes=[], summaries=[], arena={},
                  limitations=__doc__ + " Fresh process/module-init scenario, not full Dory state initialization. Allocator cache, rounding and other GPU users affect deltas. Transient probe admission uses logical sizes plus headroom; probe failure/pressure is not a performance result. No initialized weights or matrix execution occur.")
    reserve = 256 * 1024 * 1024
    directory = os.add_dll_directory(str(args.backend.resolve().parent)) if os.name == "nt" else nullcontext()
    with directory:
        lib = ct.CDLL(str(args.backend.resolve()))
        lib.coli_cuda_init.argtypes = [ct.POINTER(ct.c_int), ct.c_int]
        lib.coli_cuda_init.restype = ct.c_int
        lib.coli_cuda_shutdown.argtypes = []
        lib.coli_cuda_shutdown.restype = None
        lib.coli_cuda_mem_info.argtypes = [ct.c_int, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
        lib.coli_cuda_mem_info.restype = ct.c_int
        lib.coli_cuda_alloc_footprint.argtypes = [ct.c_size_t]
        lib.coli_cuda_alloc_footprint.restype = ct.c_size_t
        lib.coli_cuda_pipe_alloc.argtypes = [ct.c_int, ct.c_size_t]
        lib.coli_cuda_pipe_alloc.restype = ct.c_void_p
        lib.coli_cuda_pipe_free.argtypes = [ct.c_int, ct.c_void_p]
        lib.coli_cuda_pipe_free.restype = None
        device = ct.c_int(0)
        if not lib.coli_cuda_init(ct.byref(device), 1):
            raise RuntimeError("CUDA initialization refused; no fallback")

        def memory():
            free, total = ct.c_size_t(), ct.c_size_t()
            if not lib.coli_cuda_mem_info(0, ct.byref(free), ct.byref(total)):
                raise RuntimeError("CUDA memory query failed")
            return free.value, total.value

        arena = None
        try:
            result["initial_free_bytes"], result["device_total_bytes"] = memory()
            measured = {}
            for kind, sizes in requests.items():
                complete, charge = True, 0
                for size, copies in sorted(sizes.items()):
                    if size > ct.c_size_t(-1).value:
                        raise ValueError("weight size exceeds native size_t")
                    count = probe_samples(size, budget, minimum, maximum)
                    free, _ = memory()
                    if size not in measured and count * size <= max(0, free - reserve):
                        measured[size] = lib.coli_cuda_alloc_footprint(size)
                        if measured[size] < size:
                            raise RuntimeError("allocator probe undercharges payload")
                    covered = size in measured
                    complete &= covered
                    if covered:
                        charge += copies * measured[size]
                    result["probes"].append(dict(storage=kind, requested_bytes=size, copies=copies,
                                                 probe_samples=count, measured=covered,
                                                 estimated_bytes_per_allocation=measured.get(size)))
                result["summaries"].append(dict(storage=kind, all_sizes_measured=bool(complete),
                                                logical_bytes=sum(n * c for n, c in sizes.items()),
                                                covered_estimated_bytes=charge))
            free, _ = memory()
            arena_bytes = plan["linear_bytes"]
            result["arena"] = dict(requested_bytes=arena_bytes, free_before_bytes=free,
                                   eligible_logical_budget=arena_bytes <= max(0, free - reserve))
            if result["arena"]["eligible_logical_budget"]:
                arena = lib.coli_cuda_pipe_alloc(0, arena_bytes)
                result["arena"]["allocation_succeeded"] = bool(arena)
                if arena:
                    live, _ = memory()
                    result["arena"].update(free_live_bytes=live, memory_pressure=live == 0,
                                           observed_charge_bytes=max(0, free - live))
                    lib.coli_cuda_pipe_free(0, arena)
                    arena = None
                    result["arena"]["free_after_release_bytes"] = memory()[0]
            result.update(passed=True, runner_sha256=digest(Path(__file__)))
        finally:
            if arena:
                lib.coli_cuda_pipe_free(0, arena)
            lib.coli_cuda_shutdown()
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(summaries=result["summaries"], arena=result["arena"]), indent=2))


if __name__ == "__main__":
    main()
