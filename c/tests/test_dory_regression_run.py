"""Regression evidence must retain failures, skips and warning counts."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import dory_regression_run as runner


class RegressionEvidence(unittest.TestCase):
    def execute(self, code, output):
        with tempfile.TemporaryDirectory(prefix="dory-regression-mock-") as tmp:
            tmp = Path(tmp)
            compiler = tmp / "compiler"
            compiler.write_text("mock")
            args = ["regression", "--cc", str(compiler), "--scratch", str(tmp / "private"),
                    "--out", str(tmp / "result.json")]

            def run(command, **kwargs):
                self.assertEqual(command[1:], ["-m", "pytest", "tests", "-q"])
                self.assertEqual(kwargs["env"]["PYTHONUTF8"], "1")
                self.assertNotIn("GQ_EXACT", kwargs["env"])
                self.assertNotIn("COLI_CUDA_DORY_ATTN_FUSED", kwargs["env"])
                for key in ("DORY_CUDA_WEIGHT_ARENA", "COLI_CUDA_F32T",
                            "COLI_CUDA_BD_FLOAT_STATIC", "COLI_CUDA_BD_FLOAT_SUMS",
                            "COLI_CUDA_BD_FLOAT_PACKED", "COLI_CUDA_BD_FLOAT_PACKED_DECODE",
                            "DORY_CPU_SAMPLE_RADIX"):
                    self.assertNotIn(key, kwargs["env"])
                self.assertTrue(kwargs["env"]["PATH"].startswith(str(tmp)))
                return subprocess.CompletedProcess(command, code, output.encode(), b"")

            with patch.object(sys, "argv", args), patch.dict(os.environ, {
                    "GQ_EXACT": "1", "DORY_CUDA_WEIGHT_ARENA": "1",
                    "COLI_CUDA_F32T": "1", "COLI_CUDA_BD_FLOAT_STATIC": "0",
                    "COLI_CUDA_BD_FLOAT_SUMS": "1", "COLI_CUDA_BD_FLOAT_PACKED": "1",
                    "DORY_CPU_SAMPLE_RADIX": "1", "COLI_CUDA_BD_FLOAT_PACKED_DECODE": "1"}), \
                    patch.object(runner.subprocess, "run", side_effect=run):
                rc = runner.main()
            raw = (tmp / "result.json").read_text()
            self.assertNotIn(str(tmp), raw)
            self.assertEqual((tmp / "private/regression.stdout").read_text(), output)
            return rc, json.loads(raw)

    def test_complete_summary(self):
        rc, result = self.execute(0, "3000 passed, 800 skipped, 400 warnings, 4000 subtests passed in 3s")
        self.assertEqual(rc, 0)
        self.assertTrue(result["passed"])
        self.assertEqual([result[x] for x in ("tests_passed", "tests_skipped", "warnings", "subtests_passed")],
                         [3000, 800, 400, 4000])

    def test_nonzero_exit_never_passes(self):
        rc, result = self.execute(1, "1 failed, 99 passed in 3s")
        self.assertEqual(rc, 1)
        self.assertFalse(result["passed"])

    def test_success_without_summary_refused(self):
        rc, result = self.execute(0, "no valid test summary")
        self.assertEqual(rc, 1)
        self.assertFalse(result["passed"])
        self.assertTrue(result["summary_missing"])
