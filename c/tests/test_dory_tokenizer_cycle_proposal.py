import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import dory_tokenizer_cycle_proposal as proposal


def block(spec,*,wall_delta=1000000,cycle_delta=1000000):
    header=dict(worker=spec["id"],module="reference",thread_kind="current_owned_thread",thread_id=123,
                qpc_frequency=10000000,qpc_min_positive_ticks=1,qpc_first=0,cycles_first=0)
    rows=[];tick=100;cycle=100
    for i in range(8):
        rows.append(dict(module="reference",ordinal=i,encodes=64,epoch="early"if i<4 else"late",
                         counter_ok=True,ids_match=True,guards_ok=True,qpc_start_lo=tick,
                         qpc_start_hi=tick+1,qpc_end_lo=tick+1+wall_delta,qpc_end_hi=tick+2+wall_delta,
                         cycles_begin=cycle,cycles_end=cycle+cycle_delta))
        tick+=wall_delta+100;cycle+=cycle_delta+100
    return dict(header=header,rows=rows,release_elapsed_seconds=0,cleanup_elapsed_seconds=1,cleanup_ok=True)


class CycleProposalTests(unittest.TestCase):
    def test_fixed_plan_seal_budgets_order_and_denial(self):
        p=proposal.proposal();self.assertEqual(proposal.validate_plan(p),proposal.seal())
        self.assertEqual([w["case"]for w in p["workers"]],["long","short","short","long"])
        self.assertEqual(4*(8+8*64),p["max_total_encodes"])
        self.assertEqual((p["rr_max_absolute_reduction"],p["rr_median_absolute_reduction"],
                          p["early_late_median_drift"]),(.02,.01,.05))
        for w in p["workers"]:
            for orders in (w["pair_orders"][:2],w["pair_orders"][2:]):
                self.assertEqual(sorted(orders),["AB","BA"])
        for k,v in (("execution_enabled",True),("native_recorder_qualified",True),
                    ("rr_max_absolute_reduction",.03),("max_campaign_seconds",100),("warmup_encodes",32)):
            bad=copy.deepcopy(p);bad[k]=v
            with self.subTest(key=k),self.assertRaises(ValueError):proposal.validate_plan(bad)
        with patch.object(proposal.baseline,"digest")as digest:
            for authorized in (False,True):
                with self.assertRaisesRegex(ValueError,"execution disabled"):proposal.release(authorized=authorized)
            digest.assert_not_called()

    def test_stable_campaign_never_qualifies_G2_or_candidate(self):
        streams=[]
        for i,w in enumerate(proposal.proposal()["workers"]):
            s=block(w);s.update(release_elapsed_seconds=i*2,cleanup_elapsed_seconds=i*2+1);streams.append(s)
        r=proposal.replay_campaign(streams)
        self.assertTrue(r["diagnostic_sequence_complete"])
        self.assertFalse(r["reference_controls_qualified"]);self.assertFalse(r["candidate_timing_allowed"])
        self.assertFalse(r["execution_enabled"])
        self.assertEqual(sum(w["max_encodes_consumed"]for w in r["results"]),2080)

    def test_wall_cycle_signatures_do_not_compensate_noise(self):
        spec=proposal.proposal()["workers"][0]
        for kind in ("dissociated","comoving","opposed"):
            s=block(spec);s["rows"]=s["rows"][:2];row=s["rows"][1]
            row["qpc_end_lo"]+=100000;row["qpc_end_hi"]+=100000
            if kind=="comoving":row["cycles_end"]+=100000
            if kind=="opposed":row["cycles_end"]-=100000
            r=proposal.replay_worker(spec,s["header"],s["rows"])
            with self.subTest(kind=kind):
                self.assertEqual(r["decision"],"INVALID_REFERENCE_NOISE")
                self.assertEqual(r["signature"],dict(dissociated="WALL_CYCLE_DISSOCIATION",
                    comoving="CO_MOVING_EXCURSION",opposed="OPPOSED_EXCURSION")[kind])
                self.assertFalse(r["scheduling_cause_proven"])
                self.assertFalse(r["reference_controls_qualified"])
        s=block(spec);s["rows"]=s["rows"][:2]
        s["rows"][1]["cycles_end"]+=200000
        # Secondary-only movement is recorded,never substituted as wall latency.
        with self.assertRaisesRegex(ValueError,"complete diagnostic"):proposal.replay_worker(spec,s["header"],s["rows"])

    def test_counter_clock_ID_bracket_timer_and_deadline_fail_stop(self):
        spec=proposal.proposal()["workers"][0]
        for kind in ("counter","counter_before_encode","partial_work","IDs","guard","backwards",
                     "zero_cycles","cycle_wrap","bracket","short","long","deadline","float","bool",
                     "wrongmodule","wrongorder","cross_thread"):
            s=block(spec);s["rows"]=s["rows"][:1];row=s["rows"][0]
            if kind=="counter":row["counter_ok"]=False
            elif kind=="counter_before_encode":row["counter_ok"]=False;row["encodes"]=0
            elif kind=="partial_work":row["encodes"]=32
            elif kind=="IDs":row["ids_match"]=False
            elif kind=="guard":row["guards_ok"]=False
            elif kind=="backwards":row["qpc_start_lo"]=-1
            elif kind=="zero_cycles":row["cycles_end"]=row["cycles_begin"]
            elif kind=="cycle_wrap":row["cycles_end"]=1<<64
            elif kind=="bracket":row["qpc_start_hi"]+=2000
            elif kind=="short":row["qpc_end_lo"]=row["qpc_start_hi"]+100
            elif kind=="long":row["qpc_end_lo"]+=30000000;row["qpc_end_hi"]+=30000000
            elif kind=="deadline":s["header"]["qpc_first"]=0;row["qpc_start_lo"]+=140000000;row["qpc_start_hi"]+=140000000;row["qpc_end_lo"]+=140000000;row["qpc_end_hi"]+=140000000
            elif kind=="float":row["cycles_begin"]=1.0
            elif kind=="bool":row["qpc_start_lo"]=True
            elif kind=="wrongmodule":row["module"]="candidate"
            elif kind=="wrongorder":row["ordinal"]=1
            else:s["header"]["thread_kind"]="foreign_thread"
            r=proposal.replay_campaign([s])
            with self.subTest(kind=kind):
                self.assertEqual(r["started_workers"],1)
                self.assertNotEqual(r["results"][0]["decision"],"DIAGNOSTIC_BLOCK_COMPLETE")
                self.assertEqual(len(r["cancelled_workers"]),3)

    def test_median_drift_and_post_failure_records(self):
        spec=proposal.proposal()["workers"][0]
        s=block(spec)
        # 1.5% within-pair movement,below max but above median.
        for i in (1,3,5,7):
            s["rows"][i]["qpc_end_lo"]+=15000;s["rows"][i]["qpc_end_hi"]+=15000
        # Space batches so interval monotonicity remains valid.
        for i,row in enumerate(s["rows"]):
            for k in ("qpc_start_lo","qpc_start_hi","qpc_end_lo","qpc_end_hi"):row[k]+=i*20000
        self.assertEqual(proposal.replay_worker(spec,s["header"],s["rows"])["decision"],"INVALID_REFERENCE_NOISE")
        s=block(spec)
        for i,row in enumerate(s["rows"]):
            for k in ("qpc_start_lo","qpc_start_hi","qpc_end_lo","qpc_end_hi"):row[k]+=i*200000
            if i>=4:row["qpc_end_lo"]+=100000;row["qpc_end_hi"]+=100000
        self.assertEqual(proposal.replay_worker(spec,s["header"],s["rows"])["signature"],"MEDIAN_OR_DRIFT_FAILURE")
        s=block(spec);s["rows"][0]["counter_ok"]=False
        with self.assertRaisesRegex(ValueError,"after first failure"):proposal.replay_worker(spec,s["header"],s["rows"])

    def test_first_middle_last_worker_failure_and_parent_deadlines(self):
        workers=proposal.proposal()["workers"]
        for failed in (0,1,3):
            streams=[]
            for i,w in enumerate(workers):
                s=block(w);s.update(release_elapsed_seconds=i*2,cleanup_elapsed_seconds=i*2+1)
                if i==failed:s["cleanup_ok"]=False
                streams.append(s)
            r=proposal.replay_campaign(streams)
            self.assertEqual(r["started_workers"],failed+1);self.assertFalse(r["diagnostic_sequence_complete"])
        for before,after,starts in ((75,76,0),(0,15,1),(74,75,1)):
            s=block(workers[0]);s.update(release_elapsed_seconds=before,cleanup_elapsed_seconds=after)
            r=proposal.replay_campaign([s]);self.assertEqual(r["started_workers"],starts)

    def test_retained_negative_cannot_supply_missing_cycles(self):
        path=proposal.baseline.ROOT/"docs/experiments/dory-native/cpu-tokenizer-reference-live-result.json"
        r=proposal.historical_limit(json.loads(path.read_text()))
        self.assertEqual(r["signature"],"UNKNOWN_NO_THREAD_CYCLE_RECORDS")
        self.assertAlmostEqual(r["prior_wall_noise"],.07497643133049424)
        self.assertFalse(r["scheduling_cause_proven"])
