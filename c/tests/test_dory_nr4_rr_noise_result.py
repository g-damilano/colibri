"""CPU replay of published live reference-only event observations;no device calls."""

import json
import statistics
import unittest

from tools import dory_nr4_rr_noise_protocol as protocol


class RRLiveResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = json.loads((protocol.ROOT/
            "docs/experiments/dory-native/nr4-rr-noise-result.json").read_text())
        cls.plan = protocol.make_plan()

    def test_all_public_observations_reproduce_fixed_gate_decisions(self):
        self.assertEqual(self.result["plan_sha256"],protocol.canonical_sha(self.plan))
        violations = 0
        for spec,row in zip(self.plan["workers"],self.result["workers"]):
            with self.subTest(worker=spec["id"]):
                self.assertEqual(row["id"],spec["id"])
                self.assertEqual(row["condition"],spec["condition"])
                self.assertEqual(row["warmup_launches"],spec["warmup_launches"])
                self.assertEqual(len(row["quartet_event_ms"]),12)
                self.assertEqual(len(row["warmup_event_ms"]),len(spec["warmup_chunks"]))
                self.assertTrue(all(0 < t <= 20 for t in row["warmup_event_ms"]))
                gains = [protocol.prior.reduction(protocol.prior.quartet(q["orientation"],times))
                         for q,times in zip(spec["schedule"],row["quartet_event_ms"])]
                maximum = max(map(abs,gains))
                median = statistics.median(map(abs,gains))
                first = [t for times in row["quartet_event_ms"][:6] for t in times]
                last = [t for times in row["quartet_event_ms"][6:] for t in times]
                drift = abs(statistics.median(last)/statistics.median(first)-1)
                bad = [i+1 for i,g in enumerate(gains) if abs(g) > .02]
                self.assertAlmostEqual(maximum,row["max_absolute_reduction"],places=14)
                self.assertAlmostEqual(median,row["median_absolute_reduction"],places=14)
                self.assertAlmostEqual(drift,row["early_late_median_drift"],places=14)
                self.assertEqual(bad,row["violating_quartets"])
                self.assertGreater(maximum,.02)
                self.assertGreater(median,.01)
                self.assertLess(drift,.05)
                self.assertEqual(row["decision"],"NOISY_REFERENCE_BLOCK")
                violations += len(bad)
        self.assertEqual(violations,self.result["quartets_exceeding_2percent"])
        self.assertEqual(violations,19)

    def test_work_time_comparison_accounting_and_all_outcome_denial(self):
        self.assertEqual(len(self.result["workers"]),4)
        self.assertEqual(sum(w["launch_calls"] for w in self.result["workers"]),57476)
        self.assertEqual(sum(s["max_launch_calls"] for s in self.plan["workers"]),57476)
        self.assertEqual(self.result["host_reported_launch_calls"],49152+8320+4)
        timed = sum(t for w in self.result["workers"] for q in w["quartet_event_ms"] for t in q)/1000
        warm = sum(t for w in self.result["workers"] for t in w["warmup_event_ms"])/1000
        self.assertAlmostEqual(timed,self.result["measured_event_seconds"],places=12)
        self.assertAlmostEqual(warm,self.result["warmup_event_seconds"],places=12)
        self.assertLess(timed,self.plan["max_measured_event_seconds"])
        self.assertLess(warm,self.plan["max_warmup_event_seconds"])
        self.assertEqual(self.result["compared_bytes"],4*2560*4)
        self.assertEqual({w["output_sha256"] for w in self.result["workers"]},
                         {self.result["retained_reference_half_sha256"]})
        self.assertEqual(self.result["decision"],"NOISE_UNRESOLVED")
        self.assertFalse(self.result["noise_qualification_passed"])
        for field in ("candidate_timing_allowed","performance_qualified","promotion",
                      "strict_admission_qualified","thresholds_relaxed"):
            self.assertFalse(self.result[field])
        for field in ("timed_candidate_launches","candidate_modules_loaded","retries",
                      "discarded_observations","installed_mutations","unowned_processes_stopped"):
            self.assertEqual(self.result[field],0)

    def test_paired_noise_differences_do_not_support_conditioning_signal(self):
        workers = self.result["workers"]
        differences = []
        for pair in (workers[:2],workers[2:]):
            by_condition = {w["condition"]:w for w in pair}
            differences.append(by_condition["short"]["median_absolute_reduction"] -
                               by_condition["sustained"]["median_absolute_reduction"])
        self.assertEqual(differences,self.result["paired_median_noise_differences"])
        self.assertTrue(all(d < 0 for d in differences))
        self.assertEqual(protocol.prior.lf_digest(protocol.FAILED_PATH),
                         self.result["prior_failed_G2_result_lf_sha256"])
