import unittest
import tempfile
from pathlib import Path
from tools import dory_restore_cuda_compile as c


class RestoreCudaCompileTests(unittest.TestCase):
    def test_self_contained_private_include_closure(self):
        staged,files=c.snapshot()
        self.assertIn("dory_restore_native_hooks.h",staged)
        self.assertIn("cuda_chain.h",staged)
        self.assertIn("dory_cuda_attention.cuh",staged)
        for f,sha in files.items():self.assertEqual(c.base.digest(f),sha)
        self.assertIn('dory_restore_site_launch("dory_scores_kernel"',staged["cuda_chain.cu"])

    def test_object_only_strict_command_never_links_or_runs(self):
        args=c.command("nvcc","in.cu","out.obj","keep")
        self.assertIn("-c",args);self.assertNotIn("-shared",args)
        self.assertIn("-DDORY_RESTORE_NATIVE_HOOKS=1",args)
        self.assertIn("-ftz=false",args);self.assertIn("-arch=sm_120",args)
        self.assertNotIn("--use_fast_math",args)

    def test_sealed_header_is_copied_as_bytes_not_newline_translated(self):
        home=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode")
        if not home.exists():self.skipTest("approved scratch unavailable")
        staged,_=c.snapshot()
        with tempfile.TemporaryDirectory(dir=home)as tmp:
            c.stage_sources(staged,Path(tmp))
            self.assertEqual((Path(tmp)/"dory_restore_native_hooks.h").read_bytes(),
                             (c.ROOT/c.hooks.SOURCES[0]).read_bytes())
