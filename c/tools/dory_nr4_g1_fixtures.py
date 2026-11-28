"""Prepare deterministic raw G1 inputs only. No CUDA imports or device runner."""

import argparse
import hashlib
import json
from pathlib import Path
import struct


PATTERNS = ("signed_zero", "subnormal", "cancellation", "finite_range", "mixed")
WIDTHS = (256, 512, 768, 2560, 4096, 7168)
BOUNDARY_WIDTHS = (5376, 5632, 7424, 7680, 11008, 11264, 22272, 22528)
HALF_SCALES = (0x0000, 0x8000, 0x0001, 0x8001, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF)
ACTIVATIONS = {
    "signed_zero": (0, 0x80000000),
    "subnormal": (1, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000),
    "cancellation": (0x47800000, 0xC7800000, 0x3F800000, 0xBF800000,
                     0x3F800001, 0xBF800001),
    "finite_range": (0x37800000, 0xB7800000, 0x47800000, 0xC7800000,
                     0x3F000000, 0xBF000000),
}
ACTIVATIONS["mixed"] = sum(ACTIVATIONS.values(), ())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def provenance():
    root = Path(__file__).resolve().parents[2]
    paths = ("c/cuda_bd.cuh",
             "docs/experiments/dory-native/nr4-float-code-cache-compile-g0.json",
             "docs/experiments/dory-native/nr4-float-code-cache-compile-only.patch")
    return {name: sha((root / name).read_bytes().replace(b"\r\n", b"\n")) for name in paths}


def shared_bytes(width, nr):
    q = width // 4
    return nr * (q + (q >> 3) + 1) * 16


def dispatch(width, rows, cap):
    nr = min(rows, 4)
    while nr > 1 and shared_bytes(width, nr) > cap:
        nr -= 1
    if shared_bytes(width, nr) > cap:
        return None
    return dict(runtime_nr=nr, template_nr=4 if nr > 1 else 1,
                dynamic_shared_bytes=shared_bytes(width, nr),
                live_rows=[min(nr, rows - s) for s in range(0, rows, nr)])


def cases():
    """Block shapes first; rotate inputs, do not call a full factorial necessary."""
    for fmt in (113, 114):
        for wi, width in enumerate(WIDTHS):
            for rows in range(1, 9):
                yield dict(format=fmt, width=width, outputs=(1, 7, 9)[rows % 3],
                           rows=rows, pattern=PATTERNS[(wi + rows) % len(PATTERNS)],
                           shared_cap=99 * 1024, cap_kind="profile_budget_assumption")
        for width in BOUNDARY_WIDTHS:
            yield dict(format=fmt, width=width, outputs=9, rows=8,
                       pattern="mixed", shared_cap=99 * 1024,
                       cap_kind="assumed_device_width_boundary")
        # Synthetic cap boundaries force nr4->3->2->1, including tails.
        for nr in (1, 2, 3, 4):
            for delta in (-1, 0):
                yield dict(format=fmt, width=512, outputs=9, rows=8,
                           pattern="mixed", shared_cap=shared_bytes(512, nr) + delta,
                           cap_kind="synthetic_dispatch_boundary")


def weights(case):
    """Original GGUF block layout; deterministic payload, explicit finite scales."""
    fmt, width, outputs = (case[k] for k in ("format", "width", "outputs"))
    block_bytes = 176 if fmt == 113 else 210
    count = width // 256
    row_words = (count * block_bytes + 3) // 4
    result = bytearray()
    for row in range(outputs):
        data = bytearray()
        for block in range(count):
            # Cover all-zero/all-one code payloads as well as mixed bitplanes.
            kind = (row + block) % 3
            payload = bytearray(
                0 if kind == 0 else 255 if kind == 1 else
                ((j * 73 + block * 29 + row * 17) ^ (j >> 1)) & 255
                for j in range(block_bytes))
            scale = HALF_SCALES[(row + block) % len(HALF_SCALES)]
            if fmt == 113:
                struct.pack_into("<HH", payload, 0, scale,
                                 HALF_SCALES[(row + block + 3) % len(HALF_SCALES)])
            else:
                struct.pack_into("<H", payload, 208, scale)
            data.extend(payload)
        data.extend(b"\xA5" * (row_words * 4 - len(data)))
        result.extend(data)
    return bytes(result), row_words


def activations(case):
    words = ACTIVATIONS[case["pattern"]]
    # Preserve IEEE bits, including signed zero and subnormals.
    return b"".join(struct.pack("<I", words[(j + r * 3) % len(words)])
                    for r in range(case["rows"]) for j in range(case["width"]))


def prepare(output):
    output = Path(output)
    # Never overwrite a prior fixture corpus or any user-owned directory.
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for i, case in enumerate(cases()):
        w, row_words = weights(case)
        x = activations(case)
        files = {}
        for kind, data in (("weights.u32le", w), ("activations.f32le", x)):
            name = f"{i:03d}-{kind}"
            (output / name).write_bytes(data)
            files[kind] = dict(path=name, bytes=len(data), sha256=sha(data))
        entries.append(dict(id=f"NR4-G1-{i:03d}", **case, row_words=row_words,
                            logical_row_bytes=case["width"] // 256 *
                            (176 if case["format"] == 113 else 210),
                            padding_byte=165, trailing_guard_bytes=0,
                            expected_dispatch=dispatch(case["width"], case["rows"],
                                                       case["shared_cap"]),
                            output_bytes=4 * case["rows"] * case["outputs"], files=files))
    manifest = dict(schema=1, scope="CPU input preparation only; no output oracle",
                    endian="little", layouts=dict(weights="W[O,row_words] u32",
                                                  activations="x[S,I] f32", output="y[S,O] f32"),
                    gpu_execution="HOLD", gpu_runs=0, device_correctness="UNQUALIFIED",
                    comparison="complete output buffer bitwise including signed zero; finite outputs required",
                    source_lf_sha256=sha(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
                    provenance_lf_sha256=provenance(),
                    cases=entries)
    encoded = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    (output / "manifest.json").write_bytes(encoded)
    return manifest, sha(encoded)


def verify(output):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["schema"] == 1 and manifest["gpu_execution"] == "HOLD"
    assert manifest["gpu_runs"] == 0 and manifest["device_correctness"] == "UNQUALIFIED"
    assert manifest["source_lf_sha256"] == sha(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    assert manifest["provenance_lf_sha256"] == provenance()
    expected = list(cases())
    assert len(expected) == len(manifest["cases"])
    for case, entry in zip(expected, manifest["cases"]):
        assert all(entry[k] == v for k, v in case.items())
        w, rw = weights(case)
        assert rw == entry["row_words"]
        assert entry["logical_row_bytes"] == case["width"] // 256 * (176 if case["format"] == 113 else 210)
        assert entry["padding_byte"] == 165 and entry["trailing_guard_bytes"] == 0
        assert entry["output_bytes"] == 4 * case["rows"] * case["outputs"]
        assert entry["expected_dispatch"] == dispatch(case["width"], case["rows"], case["shared_cap"])
        for kind, data in (("weights.u32le", w), ("activations.f32le", activations(case))):
            item = entry["files"][kind]
            assert Path(item["path"]).name == item["path"]
            actual = (output / item["path"]).read_bytes()
            assert actual == data and len(actual) == item["bytes"] and sha(actual) == item["sha256"]
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    manifest, digest = prepare(args.output)
    verify(args.output)
    valid = [c for c in manifest["cases"] if c["expected_dispatch"]]
    result = dict(passed=True, scope=manifest["scope"], manifest_sha256=digest,
                  generator_lf_sha256=manifest["source_lf_sha256"],
                  provenance_lf_sha256=manifest["provenance_lf_sha256"],
                  cases=len(manifest["cases"]), launchable_cases=len(valid),
                  rejected_dispatch_cases=len(manifest["cases"]) - len(valid),
                  runtime_rows=sorted({c["expected_dispatch"]["runtime_nr"] for c in valid}),
                  live_rows=sorted({n for c in valid for n in c["expected_dispatch"]["live_rows"]}),
                  formats=[113, 114], widths=list(WIDTHS), patterns=list(PATTERNS),
                  boundary_widths=list(BOUNDARY_WIDTHS),
                  gpu_execution="HOLD", gpu_runs=0, device_correctness="UNQUALIFIED",
                  all_payloads_regenerated_and_byte_checked=True)
    args.receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
