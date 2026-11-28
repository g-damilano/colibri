import json
from pathlib import Path
import struct
import tempfile
import unittest

from tools import dory_nr4_g1_fixtures as fixtures


class NR4FixturesTests(unittest.TestCase):
    def test_dispatch_boundaries(self):
        for nr in (1, 2, 3, 4):
            with self.subTest(nr=nr):
                cap = fixtures.shared_bytes(512, nr)
                self.assertEqual(fixtures.dispatch(512, 8, cap)["runtime_nr"], nr)
                below = fixtures.dispatch(512, 8, cap - 1)
                self.assertEqual(below["runtime_nr"] if below else 0, nr - 1)

    def test_complete_matrix_and_tail_coverage(self):
        cases = list(fixtures.cases())
        for fmt in (113, 114):
            for width in fixtures.WIDTHS:
                group = [c for c in cases if c["format"] == fmt and c["width"] == width
                         and c["cap_kind"] == "profile_budget_assumption"]
                self.assertEqual({c["rows"] for c in group}, set(range(1, 9)))
        self.assertEqual({c["pattern"] for c in cases}, set(fixtures.PATTERNS))

    def test_width_transitions_at_assumed_budget(self):
        expected = (4, 3, 3, 2, 2, 1, 1, 0)
        for width, nr in zip(fixtures.BOUNDARY_WIDTHS, expected):
            with self.subTest(width=width):
                actual = fixtures.dispatch(width, 8, 99 * 1024)
                self.assertEqual(actual["runtime_nr"] if actual else 0, nr)
                self.assertEqual(fixtures.shared_bytes(width, 1), 9 * width // 2 + 16)

    def test_raw_buffers_finite_scales_alignment_and_zero_bits(self):
        for case in fixtures.cases():
            w, rw = fixtures.weights(case)
            self.assertEqual(len(w), rw * 4 * case["outputs"])
            block_bytes = 176 if case["format"] == 113 else 210
            for row in range(case["outputs"]):
                for block in range(case["width"] // 256):
                    at = row * rw * 4 + block * block_bytes
                    offsets = (0, 2) if case["format"] == 113 else (208,)
                    for off in offsets:
                        h, = struct.unpack_from("<H", w, at + off)
                        self.assertNotEqual(h & 0x7C00, 0x7C00)
            x = fixtures.activations(case)
            self.assertEqual(len(x), case["rows"] * case["width"] * 4)
            words = set(struct.unpack("<" + "I" * (len(x) // 4), x))
            self.assertTrue(all(v & 0x7F800000 != 0x7F800000 for v in words))
            if case["pattern"] in ("signed_zero", "mixed"):
                self.assertTrue({0, 0x80000000} <= words)

    def test_determinism_and_corruption_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            _, ha = fixtures.prepare(a)
            _, hb = fixtures.prepare(b)
            self.assertEqual(ha, hb)
            fixtures.verify(a)
            manifest = json.loads((a / "manifest.json").read_text())
            target = a / manifest["cases"][0]["files"]["weights.u32le"]["path"]
            target.write_bytes(b"bad")
            with self.assertRaises(AssertionError):
                fixtures.verify(a)
            with self.assertRaises(FileExistsError):
                fixtures.prepare(b)

    def test_manifest_cannot_claim_device_qualification(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fixtures"
            fixtures.prepare(out)
            path = out / "manifest.json"
            original = json.loads(path.read_text())
            for field, value in (("gpu_execution", "GO"), ("device_correctness", "PASS"),
                                 ("source_lf_sha256", "unbound")):
                with self.subTest(field=field):
                    changed = dict(original, **{field: value})
                    path.write_text(json.dumps(changed))
                    with self.assertRaises(AssertionError):
                        fixtures.verify(out)
