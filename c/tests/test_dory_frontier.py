import copy
import json
from pathlib import Path
import unittest

from tools.dory_frontier import extract, throughput_change


class FrontierTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[2] / (
            "docs/experiments/dory-native/fast-combined-g4-acceptance-cupti.json")
        self.document = json.loads(path.read_text())

    def test_amdahl_identity_and_full_fraction(self):
        self.assertEqual(throughput_change(0, 2), 0)
        self.assertEqual(throughput_change(.5, 1), 0)
        self.assertAlmostEqual(throughput_change(1, 1.2), 20)
        self.assertAlmostEqual(throughput_change(.5, 2), 100 / 3)

    def test_invalid_domain(self):
        for fraction, speedup in ((-1, 2), (1.1, 2), (.5, .9),
                                  (float("nan"), 2), (.5, float("inf"))):
            with self.subTest(fraction=fraction, speedup=speedup):
                with self.assertRaises(ValueError):
                    throughput_change(fraction, speedup)

    def test_evidence_blocks_and_subset(self):
        rows = extract(self.document)
        self.assertEqual([r["block"] for r in rows], ["decode", "prefill"])
        for r in rows:
            self.assertEqual(r["traced_runs"], 3)
            self.assertEqual(r["untraced_runs"], 3)
            self.assertLess(r["packed_q5_fraction_of_traced_roi"],
                            r["matrix_fraction_of_traced_roi"])
            self.assertLess(r["matrix_fraction_of_traced_roi"],
                            r["matrix_fraction_of_kernel_sum"])

    def test_refuses_identity_mismatch(self):
        self.document["cases"][0]["qpc"]["final_logits_fnv1a64"] = "bad"
        with self.assertRaisesRegex(ValueError, "identity"):
            extract(self.document)

    def test_q5_excludes_q6_and_generic_head(self):
        import statistics
        actual = extract(self.document)
        for prefill, result in zip((False, True), actual):
            expected = []
            for row in self.document["cases"]:
                if not row["traced"] or row["prefill"] != prefill:
                    continue
                a = row["activity"]
                q5 = next(k for k in a["top_kernels"]
                          if k["name"].startswith("_Z18bd_gemv_f_packed_k") and
                          "Li113E" in k["name"])
                self.assertEqual(q5["count"], 5520)
                expected.append(q5["active_sum_ms"] / a["roi_ms"])
            self.assertAlmostEqual(result["packed_q5_fraction_of_traced_roi"],
                                   statistics.median(expected))

    def test_refuses_missing_or_renamed_q5(self):
        for rename in (False, True):
            with self.subTest(rename=rename):
                bad = copy.deepcopy(self.document)
                a = next(r for r in bad["cases"] if r["traced"])["activity"]
                if rename:
                    next(k for k in a["top_kernels"] if "Li113E" in k["name"])[
                        "name"] = "unrecognized_kernel"
                else:
                    a["top_kernels"] = [k for k in a["top_kernels"]
                                        if "Li113E" not in k["name"]]
                with self.assertRaisesRegex(ValueError, "coverage"):
                    extract(bad)

    def test_refuses_overlap_and_incomplete_groups(self):
        traced = next(r for r in self.document["cases"] if r["traced"])
        bad = copy.deepcopy(self.document)
        traced["activity"]["kernel_duration_sum_ms"] *= 2
        with self.assertRaisesRegex(ValueError, "overlapping"):
            extract(self.document)
        next(r for r in bad["cases"] if r["traced"])["activity"]["kernel_groups"].pop("rope")
        with self.assertRaisesRegex(ValueError, "classification"):
            extract(bad)

    def test_refuses_unqualified_or_missing_controls(self):
        self.document["passed"] = False
        with self.assertRaisesRegex(ValueError, "unqualified"):
            extract(self.document)
        self.document["passed"] = True
        self.document["cases"] = [r for r in self.document["cases"] if r["traced"]]
        with self.assertRaisesRegex(ValueError, "controls"):
            extract(self.document)
