import copy
import json
import tempfile
from pathlib import Path
import unittest
from tools import dory_prefix_lifecycle_evidence as evidence


class LifecycleEvidenceTests(unittest.TestCase):
    def test_log_parser_keeps_interleaved_and_same_line_records(self):
        text=("[Dory prefix] prompt=19 reused=19 snapshot_bytes=12 device_bytes=24[api] POST200\n"
              "[Dory prefix] prompt=5 reused=0 snapshot_bytes=4 device_bytes=24"
              "[Dory prefix] prompt=7 reused=0 snapshot_bytes=8 device_bytes=24")
        rows=evidence.parse_log(text);self.assertEqual(len(rows),3)
        self.assertEqual([r["line"]for r in rows],[1,2,2])
        for text in("[Dory prefix] prompt=1 reused=2 snapshot_bytes=0 device_bytes=0",
                     "[Dory prefix] prompt=1 reused=0 snapshot_bytes=3 device_bytes=2"):
            with self.assertRaises(ValueError):evidence.parse_log(text)

    def test_miss_stats_zero_and_cancellation_do_not_prove_invalid_idle_owner(self):
        hit=dict(prompt=19,reused=19,snapshot_bytes=12,device_bytes=24)
        miss=dict(hit,reused=0)
        self.assertEqual(evidence.classify(hit,"cancel",dict(stats=dict(cancelled=True))),
                         "PROTECTED_REUSE_AT_PREPARE")
        case=dict(stats=dict(cache_hit_percent=0,completion_tokens=4),total_seconds=999)
        self.assertEqual(evidence.classify(hit,"repeated",case),"PROTECTED_REUSE_AT_PREPARE")
        self.assertEqual(evidence.classify(miss,"replay",case),"COMPLETED_MISS_RESAVE_PATH")
        cancelled=dict(accepted=True,chunks=0,stats=dict(cancelled=True),total_seconds=999)
        self.assertEqual(evidence.classify(miss,"prefill_cancel",cancelled),
                         "POTENTIAL_INVALID_CANCEL_WINDOW_UNMEASURED")
        self.assertEqual(evidence.classify(dict(hit,prompt=531),"prefill_cancel",cancelled),
                         "PROTECTED_REUSE_AT_PREPARE")
        self.assertEqual(evidence.classify(miss),"UNJOINED_MISS_STATE_UNKNOWN")
        self.assertEqual(evidence.classify(miss,"cancel",dict(chunks=1,stats=dict(cancelled=True))),
                         "MISS_WITH_DATA_RESAVE_PATH")
        self.assertEqual(evidence.classify(miss,"cancel",dict(stats=dict(cancelled=True))),"CANCEL_STATE_UNKNOWN")

    def test_source_event_basis_and_sequence_schema(self):
        files={};evidence.source_basis(files)
        self.assertIn(str((evidence.ROOT/"c/dory_serve.h").resolve()),files)
        g=dict(warmup={},repeated=[{}]*3,different_prompt={},replay={},cancel={},recovered={},
               prefill_cancel=None)
        self.assertEqual(len(evidence.cases(g)),8)
        g.update(prefill_cancel={},prefill_recovered={})
        self.assertEqual(len(evidence.cases(g)),10)

    def test_retained_mapping_replay_is_read_only_and_not_eligibility(self):
        private=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode")
        if not(private/"dory-prefix-protocol-per-loop-v1").exists():self.skipTest("private historical logs unavailable")
        r=evidence.analyze(evidence.ROOT/"docs/experiments/dory-native",private)
        self.assertTrue(r["passed"]);self.assertFalse(r["missing_private_logs"])
        self.assertEqual(r["diagnostic_records"],81)
        self.assertFalse(r["real_traffic_eligibility_established"])
        self.assertFalse(r["checked_retirement_proven"])
        self.assertEqual(r["persistent_invalid_windows_demonstrated"],0)
        self.assertTrue(all(o["invalid_interval_seconds"]is None for o in r["observations"]))
        self.assertEqual(r["classification_counts"].get("POTENTIAL_INVALID_CANCEL_WINDOW_UNMEASURED",0),0)

    def test_missing_raw_logs_remain_unknown_and_corrupt_associations_reject(self):
        private=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode")
        if not(private/"dory-prefix-protocol-per-loop-v1").exists():self.skipTest("private historical logs unavailable")
        public=evidence.ROOT/"docs/experiments/dory-native"
        with tempfile.TemporaryDirectory(dir=private)as tmp:
            empty=Path(tmp)/"not-present"
            r=evidence.analyze(public,empty)
            self.assertEqual(len(r["missing_private_logs"]),16)
            self.assertFalse(empty.exists())
            self.assertFalse(r["real_traffic_eligibility_established"])
            self.assertTrue(all(g["raw_status"]=="missing"for g in r["groups"]))
            changed=Path(tmp)/evidence.REPORTS[0]
            report=json.loads((public/evidence.REPORTS[0]).read_text())
            report["groups"][0]["private_stderr_sha256"]="0"*64
            changed.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,"stderr identity"):evidence.analyze(tmp,private)
            report=json.loads((public/evidence.REPORTS[0]).read_text())
            enabled=next(g for g in report["groups"]if g["enabled"])
            enabled["repeated"].append(copy.deepcopy(enabled["repeated"][0]))
            changed.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,"sequence coverage"):evidence.analyze(tmp,private)
