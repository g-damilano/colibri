import copy
import itertools
import math
import statistics
import unittest

from tools import dory_nr4_performance_protocol as protocol
from tools import dory_nr4_g1_fixtures as fixtures


def records(spec, gain=0., rr_gain=0., drift=1.):
    rows = []
    for entry in spec["schedule"]:
        effect = gain if entry["stage"] == "rc" else rr_gain
        reference, candidate = 2., 2.*(1-effect)
        times = ([reference, candidate, candidate, reference] if entry["orientation"] == "ABBA"
                 else [candidate, reference, reference, candidate])
        if entry["stage"] == "rr_post":
            times = [t*drift for t in times]
        rows.append(dict(entry, event_ms=times, iterations=256))
    return rows


class PerformanceProtocolTests(unittest.TestCase):
    def setUp(self):
        self.plan = protocol.make_plan()
        self.spec = next(s for s in self.plan["shapes"] if s["id"] == "P0")

    def test_reproducible_geometry_source_and_NR1_controls(self):
        self.assertEqual(self.plan, protocol.make_plan())
        self.assertFalse(self.plan["measurement_policy_approved"])
        self.assertFalse(self.plan["gpu_timing_authorized"])
        self.assertEqual(self.plan["gpu_runs"], 0)
        self.assertEqual(len(self.plan["shapes"]), 8)
        for s in self.plan["shapes"]:
            d = fixtures.dispatch(s["width"], s["rows"], 101376)
            self.assertEqual(d["runtime_nr"], s["runtime_nr"])
            self.assertEqual(d["template_nr"], s["template_nr"])
            self.assertEqual(s["runtime_nr"] == 1, s["role"] == "negative_control")
        self.assertEqual({s["runtime_nr"] for s in self.plan["shapes"]
                          if s["role"] == "primary"}, {2, 3, 4})

    def test_balanced_schedule_and_hard_work_caps(self):
        for s in self.plan["shapes"]:
            self.assertEqual(len(s["schedule"]), 24)
            for stage, count in (("rr_pre", 6), ("rc", 12), ("rr_post", 6)):
                subset = [q for q in s["schedule"] if q["stage"] == stage]
                self.assertEqual(len(subset), count)
                self.assertEqual(sum(q["orientation"] == "ABBA" for q in subset), count//2)
        timed = len(self.plan["shapes"])*24*4*256
        warm = len(self.plan["shapes"])*2*32
        correctness = len(self.plan["shapes"])*2
        self.assertEqual(timed+warm+correctness, self.plan["max_total_launch_calls"])
        self.assertEqual(self.plan["screening_order"][0][0], "N")
        self.assertEqual(self.plan["screening_order"][-1][0], "N")
        self.assertFalse(set(self.plan["screening_order"]) & set(self.plan["held_out_order"]))

    def test_rotating_allocation_uses_known_cache_and_fails_closed(self):
        for s in self.plan["shapes"]:
            if s["cache_block"] != "rotating_weights":
                continue
            other = 4*s["rows"]*(s["width"]+2*s["outputs"])
            copies = protocol.rotating_copies(64*1024*1024, s["weight_bytes"], other)
            self.assertGreater(copies*s["weight_bytes"], 128*1024*1024)
            self.assertLessEqual(copies*s["weight_bytes"]+other, 256*1024*1024)
        for args in ((0, 100, 0), (True, 100, 0), (64*1024*1024, 1, 0),
                     (128*1024*1024, 15*1024*1024, 100)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                protocol.rotating_copies(*args)

    def test_quartet_sign_units_and_exact_randomization(self):
        self.assertAlmostEqual(protocol.quartet("ABBA", [2, 1.9, 1.9, 2]),
                               protocol.quartet("BAAB", [1.9, 2, 2, 1.9]))
        orientations = ["ABBA"]*6+["BAAB"]*6
        score = math.log(2/1.9)
        self.assertAlmostEqual(protocol.exact_p(orientations, [score]*12), 1/924)
        self.assertEqual(protocol.exact_p(orientations, [0.]*12), 1.)
        self.assertAlmostEqual(protocol.reduction(score), .05)
        self.assertAlmostEqual(protocol.exact_p(orientations, [-score]*12, slower=True), 1/924)

    def test_exact_p_matches_independent_enumeration(self):
        orientations = ["ABBA", "BAAB"]*6
        raw = [.01, -.03, .02, -.01, .04, -.02, .01, -.04, .03, -.01, .02, -.03]
        scores = [x if o == "ABBA" else -x for o, x in zip(orientations, raw)]
        statistics_ = []
        for positive in itertools.combinations(range(12), 6):
            statistics_.append(statistics.mean(x if i in positive else -x for i, x in enumerate(raw)))
        p = sum(x >= statistics.mean(scores)-1e-12 for x in statistics_)/924
        self.assertAlmostEqual(protocol.exact_p(orientations, scores), p)

    def test_positive_regression_inconclusive_and_no_automatic_qualification(self):
        for gain, decision in ((.06, "PROMISING"), (-.06, "REGRESSION"), (.01, "INCONCLUSIVE")):
            with self.subTest(gain=gain):
                result = protocol.analyze_shape(self.spec, records(self.spec, gain=gain))
                self.assertEqual(result["decision"], decision)
                self.assertFalse(result["performance_qualified"])
                self.assertIn("not a confidence interval", result["uncertainty_scope"])

    def test_noise_and_NR1_do_not_become_candidate_regressions(self):
        self.assertEqual(protocol.analyze_shape(self.spec, records(self.spec, gain=.10, rr_gain=.04))
                         ["decision"], "INVALID_NOISE")
        self.assertEqual(protocol.analyze_shape(self.spec, records(self.spec, gain=.10, drift=1.08))
                         ["decision"], "INVALID_NOISE")
        control = next(s for s in self.plan["shapes"] if s["id"] == "N0")
        self.assertEqual(protocol.analyze_shape(control, records(control))["decision"], "PASS_CONTROL")
        self.assertEqual(protocol.analyze_shape(control, records(control, gain=.06))["decision"],
                         "INVALID_NR1_CONTROL")

    def test_invalid_records_not_silent_dropped_samples(self):
        examples = []
        r = records(self.spec); r.pop(); examples.append(r)
        r = records(self.spec); r[0]["event_ms"][0] = float("nan"); examples.append(r)
        r = records(self.spec); r[0]["event_ms"][0] = .1; examples.append(r)
        r = records(self.spec); r[0]["event_ms"][0] = 21.; examples.append(r)
        r = records(self.spec); r[0]["iterations"] = 128; examples.append(r)
        r = records(self.spec); r[0]["orientation"] = "wrong"; examples.append(r)
        for r in examples:
            with self.subTest(record=r[0]):
                self.assertEqual(protocol.analyze_shape(self.spec, r)["decision"], "INVALID_RECORD")
        with self.assertRaises(ValueError):
            protocol.exact_p(["ABBA"]*12, [0.]*12)

    def test_threshold_uses_controls_and_all_quartets(self):
        result = protocol.analyze_shape(self.spec, records(self.spec, gain=.035, rr_gain=.019))
        # Median RR bias is itself too large: invalid, not a compensated score.
        self.assertEqual(result["decision"], "INVALID_NOISE")
        r = records(self.spec, gain=.035)
        first = r[0]
        first["event_ms"] = ([2., 1.962, 1.962, 2.] if first["orientation"] == "ABBA"
                            else [1.962, 2., 2., 1.962])
        result = protocol.analyze_shape(self.spec, r)
        self.assertAlmostEqual(result["effect_floor"], .038)
        self.assertEqual(result["decision"], "INCONCLUSIVE")
        r = records(self.spec, gain=.06)
        rc = next(x for x in r if x["stage"] == "rc")
        rc["event_ms"] = [2., 2., 2., 2.]
        self.assertEqual(protocol.analyze_shape(self.spec, r)["decision"], "INCONCLUSIVE")

    def test_early_futility_is_not_qualified_regression(self):
        orientations = ["ABBA", "BAAB"]*2
        batches = [[2, 2.1, 2.1, 2] if o == "ABBA" else [2.1, 2, 2, 2.1]
                   for o in orientations]
        self.assertEqual(protocol.early_futility(orientations, batches), "STOP_FUTILITY")
        self.assertEqual(protocol.early_futility(orientations, [[2]*4]*4), "CONTINUE_FIXED_PLAN")

    def test_policy_controls_and_held_out_are_conjunctive(self):
        results = {s["id"]: protocol.analyze_shape(
            s, records(s, gain=0. if s["role"] == "negative_control" else .06))
                   for s in self.plan["shapes"]}
        self.assertEqual(protocol.campaign_decision(self.plan, results), "POLICY_APPROVAL_REQUIRED")
        self.assertEqual(protocol.campaign_decision(self.plan, results, approved=True),
                         "SCOPED_SIGNAL_REQUIRES_ARTIFACT_AND_LIVE_VALIDATION")
        results["N0"]["decision"] = "INVALID_NR1_CONTROL"
        self.assertEqual(protocol.campaign_decision(self.plan, results, approved=True),
                         "INVALID_OR_INCOMPLETE_CONTROLS")
        results["N0"]["decision"] = "PASS_CONTROL"
        results["P0"]["decision"] = "INCONCLUSIVE"
        self.assertEqual(protocol.campaign_decision(self.plan, results, approved=True),
                         "NO_ADVANCE_TO_HELD_OUT")
        results["P0"]["decision"] = "PROMISING"
        results["H0"]["decision"] = "INCONCLUSIVE"
        self.assertEqual(protocol.campaign_decision(self.plan, results, approved=True),
                         "HELD_OUT_INCOMPLETE_OR_NOT_CONFIRMED")
