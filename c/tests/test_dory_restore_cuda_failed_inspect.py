import unittest
import json
from tools import dory_restore_cuda_failed_inspect as inspect
from tools import dory_restore_hooks_build as hooks
from tools import dory_prefix_restore_launch_audit as audit


class FailedObjectInspectionTests(unittest.TestCase):
    def test_failed_build_cannot_be_upgraded_by_matching_device_code(self):
        r=inspect.disposition(False,{"kernel":True})
        self.assertFalse(r["native_build_qualified"])
        self.assertFalse(r["G1_selected"])
        self.assertFalse(r["live_release_available"])
        with self.assertRaises(ValueError):inspect.disposition(True,{"kernel":True})

    def test_separate_role_worker_design_exceeds_current_sealed_start_cap(self):
        plan=json.loads(audit.PLAN.read_text(encoding="utf-8"))
        variants=len(plan["synthetic_blocks"]["copy_k"])*len(plan["synthetic_blocks"]["fused_attention"])
        self.assertEqual(variants*2,8)
        self.assertGreater(variants*2,plan["max_private_process_starts"])
        # The current exported registration is single-role/single-instance.
        self.assertIn("if(dory_restore_native::active)return 0;",hooks.overlays()["cuda_chain.cu"])
