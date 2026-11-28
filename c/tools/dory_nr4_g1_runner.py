"""Identity-bound NR4 G1 orchestration. Device admission is deliberately HOLD."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

try:
    from . import dory_nr4_g1_fixtures as fixtures
except ImportError:
    import dory_nr4_g1_fixtures as fixtures


class GateError(RuntimeError):
    pass


def require(condition, reason):
    if not condition:
        raise GateError(reason)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_identity(identity):
    """Pin binaries, source and explicit mode; historical DLLs are not workers."""
    require(identity.get("schema") == 1, "identity schema")
    require(identity.get("kind") in ("cpu_protocol_standin", "cuda_fixture_worker"), "worker kind")
    for mode in ("reference", "candidate"):
        row = identity[mode]
        require(row["macro"] == (0 if mode == "reference" else 1), "compile macro identity")
        require(digest(row["path"]) == row["sha256"], "worker binary identity")
        if identity["kind"] == "cuda_fixture_worker":
            try:
                from .dory_nr4_g1_linked import check_linked_identity
            except ImportError:
                from dory_nr4_g1_linked import check_linked_identity
            check_linked_identity(row)
    require(identity["reference"]["sha256"] != identity["candidate"]["sha256"],
            "reference and candidate must be distinct artifacts")
    require(bool(identity.get("sources")), "missing worker/source provenance")
    for row in identity["sources"]:
        require(digest(row["path"]) == row["sha256"], "worker/source identity")


def admit_gpu(_identity):
    # No bool, env var, unsigned JSON grant or idle snapshot can release this.
    # Integrate a reviewed owner/interval provider before adding a device path.
    raise GateError("GPU HOLD: no qualified exclusive-ownership/interval provider")


def compare_buffers(reference, candidate, expected_bytes):
    require(expected_bytes > 0 and expected_bytes % 4 == 0, "invalid output shape")
    require(len(reference) == len(candidate) == expected_bytes, "complete output buffer length")
    a = struct.unpack("<" + "f" * (expected_bytes // 4), reference)
    b = struct.unpack("<" + "f" * (expected_bytes // 4), candidate)
    require(all(math.isfinite(x) for x in a + b), "nonfinite device output")
    require(reference == candidate, "complete-buffer bitwise mismatch")
    return dict(bitwise_equal=True, finite=True, compared_bytes=expected_bytes,
                absolute_error=0.0, rmse=0.0,
                cosine=1.0 if any(x != 0 for x in a) else None,
                cosine_scope="whole buffer; null for zero norm", exact_top1=True)


def validate_response(case, mode, response, identity):
    expected = case["expected_dispatch"]
    require(response.get("schema") == 1 and response.get("case_id") == case["id"], "case identity")
    require(response.get("mode") == mode, "response mode")
    require(response.get("macro") == identity[mode]["macro"], "response compile macro")
    require(response.get("worker_sha256") == identity[mode]["sha256"], "response worker identity")
    require(response.get("input_sha256") == {k: v["sha256"] for k, v in case["files"].items()},
            "response input identity")
    # Native stdout precedes cleanup; only a successful process exit commits it.
    require(response.get("exit_code") == 0, "worker process/cleanup failed")
    require(response.get("cleanup_verified") is True, "worker containment cleanup unverified")
    require(response.get("requested_cap") == case["shared_cap"], "requested shared cap")
    if expected is None:
        require(response.get("status") == "rejected" and response.get("launches") == 0,
                "invalid geometry was launched")
        require(response.get("output") == b"", "rejected case has output")
        return
    require(response.get("status") == "ok" and response.get("launches") == 1, "launch status")
    require(response.get("float_path") is True and response.get("packed") is True,
            "not explicit packed float path")
    require(response.get("dispatch") == expected, "host launch parameters mismatch")
    require(response.get("grid") == [min((case["outputs"] + 7) // 8, 1024),
                                    len(expected["live_rows"])], "grid mismatch")
    require(response.get("threads") == 256, "thread geometry")
    require(response.get("device") == identity["device"], "device mismatch")
    require(response.get("launch_error_checked") is True and response.get("synchronized") is True,
            "unchecked asynchronous launch")
    require(response.get("queried_cap", -1) >= case["shared_cap"], "unsupported shared budget")
    require(isinstance(response.get("output"), bytes), "missing raw output buffer")


def check_inputs(corpus, case):
    for item in case["files"].values():
        require(Path(item["path"]).name == item["path"], "unsafe fixture path")
        path = Path(corpus) / item["path"]
        require(path.stat().st_size == item["bytes"] and digest(path) == item["sha256"],
                "fixture input changed")


def verified_corpus(corpus, identity):
    """Explicit checks remain active under python -O (not assert based)."""
    path = Path(corpus) / "manifest.json"
    require(digest(path) == identity["manifest_sha256"], "corpus manifest identity")
    manifest = json.loads(path.read_text())
    require(manifest["schema"] == 1 and manifest["gpu_execution"] == "HOLD" and
            manifest["gpu_runs"] == 0 and manifest["device_correctness"] == "UNQUALIFIED",
            "invalid preparation scope")
    require(manifest["source_lf_sha256"] == fixtures.sha(
        Path(fixtures.__file__).read_bytes().replace(b"\r\n", b"\n")), "fixture generator identity")
    require(manifest["provenance_lf_sha256"] == fixtures.provenance(), "fixture source provenance")
    expected = list(fixtures.cases())
    require(len(manifest["cases"]) == len(expected), "fixture case count")
    for i, (case, entry) in enumerate(zip(expected, manifest["cases"])):
        require(entry["id"] == f"NR4-G1-{i:03d}" and all(entry[k] == v for k, v in case.items()),
                "fixture shape identity")
        w, rw = fixtures.weights(case)
        require(entry["row_words"] == rw and
                entry["output_bytes"] == 4 * case["rows"] * case["outputs"], "fixture buffer shape")
        require(entry["expected_dispatch"] == fixtures.dispatch(
            case["width"], case["rows"], case["shared_cap"]), "fixture dispatch identity")
        for kind, data in (("weights.u32le", w), ("activations.f32le", fixtures.activations(case))):
            item = entry["files"][kind]
            require(item["bytes"] == len(data) and item["sha256"] == fixtures.sha(data),
                    "fixture payload identity")
        check_inputs(corpus, entry)
    return manifest


def compare_corpus(corpus, identity, transport, *, cpu_standin=False):
    """Transport is supplied by CPU tests; no CUDA transport is installed here."""
    # Admission precedes even fixture reads/transport calls. Caller flags cannot
    # turn a CUDA artifact into a CPU stand-in.
    if not (cpu_standin and identity["kind"] == "cpu_protocol_standin"):
        admit_gpu(identity)
    check_identity(identity)
    manifest = verified_corpus(corpus, identity)
    results = []
    for case in manifest["cases"]:
        responses = []
        for mode in ("reference", "candidate"):
            check_identity(identity)  # Catch binary changes between requests.
            check_inputs(corpus, case)
            response = transport(Path(corpus), case, mode, identity)
            check_identity(identity)
            check_inputs(corpus, case)
            validate_response(case, mode, response, identity)
            responses.append(response)
        if case["expected_dispatch"] is None:
            result = dict(rejected_without_launch=True)
        else:
            result = compare_buffers(responses[0]["output"], responses[1]["output"], case["output_bytes"])
        results.append(dict(case_id=case["id"], **result))
    return dict(passed=True, scope="CPU protocol simulation only" if cpu_standin else "device G1",
                gpu_runs=0 if cpu_standin else None, device_correctness="UNQUALIFIED",
                cases=len(results), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    identity = json.loads(args.identity.read_text())
    check_identity(identity)
    if not args.check_only:
        admit_gpu(identity)  # Must not load/spawn a worker before this gate.
    manifest = verified_corpus(args.corpus, identity)
    print(json.dumps(dict(passed=True, scope="identity and input check only",
                          cases=len(manifest["cases"]), gpu_execution="HOLD", gpu_runs=0)))


if __name__ == "__main__":
    main()
