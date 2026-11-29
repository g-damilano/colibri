import copy
import json
import unittest
from tools import dory_restore_process_diagnostic as d


class RestoreProcessDiagnosticTests(unittest.TestCase):
    def test_noncompensatory_separate_exit_and_job_gate(self):
        self.assertTrue(d.gate(0,0,0,False,True))
        for fields in((7,0,0,False,True),(0,7,0,False,True),(0,0,1,False,True),
                       (None,None,None,True,True),(0,0,0,False,False),
                       (True,0,0,False,True),(0,0,0,True,True)):
            with self.subTest(fields=fields):self.assertFalse(d.gate(*fields))

    def test_four_worker_proposal_preserves_case_and_process_bounds(self):
        path=d.base.ROOT/"docs/experiments/dory-native/prefix-selective-restore-g1-plan.json"
        original=json.loads(path.read_text(encoding="utf-8"));before=copy.deepcopy(original)
        p=d.four_worker_proposal(original)
        self.assertEqual(original,before);self.assertEqual(len(p["groups"]),4)
        self.assertEqual(sum(g["synthetic_paired_cases"]for g in p["groups"]),72)
        self.assertEqual(sum(g["actual_model_paired_cases"]for g in p["groups"]),8)
        self.assertFalse(p["execution_enabled"]);self.assertFalse(p["native_router_qualified"])
        self.assertFalse(p["old_artifact_pins_changed"])
        bad=copy.deepcopy(original);bad["max_private_process_starts"]=8
        with self.assertRaises(ValueError):d.four_worker_proposal(bad)

    def test_default_denies_nonfixture_launch(self):
        with self.assertRaises(ValueError):d.run_fixture("compiler","unused",authorized=True)
        with self.assertRaises(ValueError):d.run_fixture("zero","unused")
