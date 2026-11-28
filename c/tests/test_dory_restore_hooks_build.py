import unittest
from tools import dory_restore_hooks_build as b


class RestoreHooksBuildTests(unittest.TestCase):
    def test_private_overlay_hard_ordinary_launch_and_checked_release(self):
        r=b.overlays();compat=r["backend_gpu_compat.h"];chain=r["cuda_chain.cu"]
        start=compat.index('#include "dory_restore_native_hooks.h"')
        end=compat.index("\n#else",start)
        self.assertNotIn("cudaLaunchKernelEx",compat[start:end])
        self.assertIn('std::getenv("COLI_CUDA_PDL")',compat[start:end])
        self.assertEqual(chain.count("dory_restore_site_launch(\""),7)
        self.assertIn("h.checked_cleanup(",chain)
        self.assertIn("if(!ok){c->lost=1;return;}",chain)
        self.assertNotEqual(chain,(b.ROOT/"c/cuda_chain.cu").read_text(encoding="utf-8"))

    def test_hook_requires_explicit_opt_in(self):
        text=(b.ROOT/b.SOURCES[0]).read_text(encoding="utf-8")
        self.assertIn("#ifndef DORY_RESTORE_NATIVE_HOOKS",text)
        self.assertIn("#error Explicit isolated harness opt-in required.",text)
        self.assertIn("std::abort()",text)
