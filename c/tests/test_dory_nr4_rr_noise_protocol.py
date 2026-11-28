import copy
import math
import unittest
from unittest.mock import patch

from tools import dory_nr4_rr_noise_protocol as noise


def synthetic(spec, gain=0., late_scale=1.):
    rows = []
    for q in spec["schedule"]:
        a, b = 2., 2.*(1-gain)
        times = [a,b,b,a] if q["orientation"] == "ABBA" else [b,a,a,b]
        if q["epoch"] == "late":
            times = [t*late_scale for t in times]
        rows.append(dict(q, iterations=256, event_ms=times,
                         enqueue_ms=[.1]*4, wall_ms=[3.]*4))
    return dict(worker_id=spec["id"], condition=spec["condition"], module="reference",
                correctness_bitwise_equal=True, cleanup_ok=True, worker_seconds=1.,
                warmup=[dict(module="reference", launches=n, event_ms=n/64.)
                        for n in spec["warmup_chunks"]],
                quartets=rows, launch_calls=spec["max_launch_calls"], timed_candidate_launches=0)


class RRNoiseProtocolTests(unittest.TestCase):
    def setUp(self):
        self.plan = noise.make_plan()

    def test_exact_failed_evidence_scope_and_no_candidate(self):
        self.assertEqual(self.plan, noise.make_plan())
        self.assertEqual(self.plan["shape"]["width"],7168)
        self.assertEqual(self.plan["shape"]["outputs"],2560)
        self.assertEqual(self.plan["shape"]["runtime_nr"],1)
        self.assertEqual(self.plan["module_allowlist"],["reference"])
        self.assertFalse(self.plan["launch_authorized"])
        self.assertEqual(self.plan["gpu_runs"],0)
        self.assertEqual(self.plan["failed_result_lf_sha256"],noise.FAILED_SHA)
        with patch.object(noise.prior,"lf_digest",return_value="changed"):
            with self.assertRaisesRegex(ValueError,"failed-run identity"):
                noise.make_plan()

    def test_mirrored_order_blocks_balance_and_work_caps(self):
        order = self.plan["worker_order"]
        self.assertNotEqual(order[0],order[1])
        self.assertEqual(order, list(reversed(order)))
        self.assertEqual(sorted(order),["short","short","sustained","sustained"])
        calls = timed = warm = 0
        for spec in self.plan["workers"]:
            self.assertEqual(sum(spec["warmup_chunks"]),spec["warmup_launches"])
            self.assertTrue(all(0 < n <= 256 for n in spec["warmup_chunks"]))
            for epoch in ("early","late"):
                rows = [q for q in spec["schedule"] if q["epoch"] == epoch]
                self.assertEqual(len(rows),6)
                self.assertEqual(sum(q["orientation"]=="ABBA" for q in rows),3)
                self.assertTrue(all(q["module"]=="reference" for q in rows))
            self.assertEqual(spec["max_launch_calls"],1+spec["warmup_launches"]+12*4*256)
            calls += spec["max_launch_calls"]
            timed += 12*4*.020
            warm += len(spec["warmup_chunks"])*.020
        self.assertEqual(calls,57476)
        self.assertEqual(calls,self.plan["max_launch_calls"])
        self.assertAlmostEqual(timed,self.plan["max_measured_event_seconds"])
        self.assertAlmostEqual(warm,self.plan["max_warmup_event_seconds"])
        self.assertLessEqual(timed+warm,5.)
        self.assertEqual(self.plan["gates"]["rr_max_absolute_reduction"],.02)

    def test_reject_plan_scope_gate_budget_or_candidate_changes(self):
        for field, value in (("gates",dict(noise.GATES,rr_max_absolute_reduction=.03)),
                             ("module_allowlist",["reference","candidate"]),
                             ("max_workers",5),("seed",0),("launch_authorized",True)):
            bad = copy.deepcopy(self.plan)
            bad[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,"sealed"):
                noise.validate_plan(bad)

    def test_order_balance_cancels_affine_position_in_descriptive_contrast(self):
        # Arithmetic design property only;physical carryover/nonlinear drift unproved.
        by_condition = {
            c: [2.+.1*i for i,s in enumerate(self.plan["workers"]) if s["condition"]==c]
            for c in ("short","sustained")}
        self.assertAlmostEqual(sum(by_condition["short"])/2,
                               sum(by_condition["sustained"])/2)

    def test_all_noise_retained_not_discarded_or_reopened(self):
        spec = self.plan["workers"][0]
        result = noise.analyze_worker(spec,synthetic(spec,gain=-.04))
        self.assertEqual(result["decision"],"NOISY_REFERENCE_BLOCK")
        self.assertEqual(result["all_quartets_retained"],12)
        self.assertEqual(result["violating_quartets"],list(range(1,13)))
        self.assertFalse(result["candidate_timing_allowed"])
        self.assertFalse(result["performance_qualified"])
        partial = synthetic(spec)
        partial["quartets"] = partial["quartets"][:4]
        self.assertEqual(noise.analyze_worker(spec,partial)["decision"],"INVALID_RECORD_STOP")

    def test_separate_maximum_median_and_drift_gates(self):
        spec = self.plan["workers"][0]
        for gain, scale in ((.04,1.),(.015,1.),(0.,1.08)):
            with self.subTest(gain=gain,scale=scale):
                result = noise.analyze_worker(spec,synthetic(spec,gain=gain,late_scale=scale))
                self.assertEqual(result["decision"],"NOISY_REFERENCE_BLOCK")
        good = noise.analyze_worker(spec,synthetic(spec,gain=.005))
        self.assertEqual(good["decision"],"STABLE_REFERENCE_BLOCK")

    def test_bad_safety_identity_time_counter_records_fail_closed(self):
        spec = self.plan["workers"][0]
        for kind in ("module","cleanup","correctness","worker_id","condition","deadline","warmcount",
                     "warmtimer","iterations","orientation","nan","batchbound","counter","candidate",
                     "host","wall_order"):
            record = synthetic(spec)
            if kind=="module":record["quartets"][0]["module"]="candidate"
            elif kind=="cleanup":record["cleanup_ok"]=False
            elif kind=="correctness":record["correctness_bitwise_equal"]=False
            elif kind=="worker_id":record["worker_id"]="RR-9"
            elif kind=="condition":record["condition"]="tuned"
            elif kind=="deadline":record["worker_seconds"]=41.
            elif kind=="warmcount":record["warmup"][0]["launches"]+=1
            elif kind=="warmtimer":record["warmup"][0]["event_ms"]=21.
            elif kind=="iterations":record["quartets"][0]["iterations"]=512
            elif kind=="orientation":record["quartets"][0]["orientation"]="unknown"
            elif kind=="nan":record["quartets"][0]["event_ms"][0]=math.nan
            elif kind=="batchbound":record["quartets"][0]["event_ms"][0]=.1
            elif kind=="counter":record["launch_calls"]+=1
            elif kind=="candidate":record["timed_candidate_launches"]=1
            elif kind=="host":record["quartets"][0]["wall_ms"][0]=math.inf
            else:record["quartets"][0]["wall_ms"][0]=.01
            with self.subTest(kind=kind):
                self.assertEqual(noise.analyze_worker(spec,record)["decision"],"INVALID_RECORD_STOP")

    def test_all_campaign_outcomes_keep_candidate_disabled(self):
        cases = (
            (0.,0.,"BOTH_STABLE_NO_REOPEN"),
            (.03,.0,"CONDITIONING_SIGNAL_REQUIRES_FRESH_VALIDATION"),
            (.0,.03,"SHORT_ONLY_STABLE_NO_CONDITIONING_BENEFIT"),
            (.03,.03,"NOISE_UNRESOLVED"),
        )
        for short, sustained, decision in cases:
            records = [synthetic(s,gain=short if s["condition"]=="short" else sustained)
                       for s in self.plan["workers"]]
            with self.subTest(decision=decision):
                result = noise.analyze_campaign(self.plan,records)
                self.assertEqual(result["decision"],decision)
                self.assertEqual(result["launch_calls"],self.plan["max_launch_calls"])
                self.assertFalse(result["candidate_timing_allowed"])
                self.assertFalse(result["performance_qualified"])

    def test_one_favorable_replicate_cannot_rescue_noisy_condition(self):
        records = [synthetic(s) for s in self.plan["workers"]]
        short_index = next(i for i,s in enumerate(self.plan["workers"]) if s["condition"]=="short")
        records[short_index] = synthetic(self.plan["workers"][short_index],gain=.04)
        result = noise.analyze_campaign(self.plan,records)
        self.assertEqual(result["decision"],"INCONCLUSIVE_NO_REOPEN")
        self.assertFalse(result["candidate_timing_allowed"])

    def test_prefix_incomplete_and_hard_failures_cancel_later_records(self):
        all_rows = [synthetic(s) for s in self.plan["workers"]]
        for n in range(4):
            result = noise.analyze_campaign(self.plan,all_rows[:n])
            self.assertEqual(result["decision"],"INCOMPLETE_NO_REOPEN")
        for position in (0,1,3):
            records = copy.deepcopy(all_rows)
            records[position]["cleanup_ok"] = False
            result = noise.analyze_campaign(self.plan,records)
            self.assertEqual(result["decision"],"INVALID_RECORD_STOP")
            self.assertEqual(len(result["workers"]),position+1)
            self.assertTrue(result["later_workers_must_not_start"])
        self.assertEqual(noise.analyze_campaign(self.plan,all_rows+[all_rows[0]])["decision"],
                         "INVALID_RECORD_STOP")
