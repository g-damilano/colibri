import unittest
from pathlib import Path
from tools import dory_owned_job_qualify as q


class OwnedJobAdapterTests(unittest.TestCase):
    def test_collector_addition_preserves_exit_and_grace_gates(self):
        if not Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-restore-sealed-compile-v1\compile.private.json").exists():
            self.skipTest("private E151 controller seal unavailable")
        text=q.adapter_source()
        compile(text,"private_adapter","exec")
        self.assertIn("time.monotonic()+.5",text)
        self.assertIn('overall(result["compiler_exit"],result)',text)
        self.assertIn('owner_generation=identity.bootstrap_generation(process.pid,job)',text)
        self.assertLess(text.index('result["owned_members_before_cleanup"]=identity.collect'),
                        text.index('transport.terminate_job(job)'))
        self.assertIn('result.get("owned_members_before_cleanup",{}).get("complete")is True',text)
        self.assertIn('G1_selected=False,live_release_available=False',text)
