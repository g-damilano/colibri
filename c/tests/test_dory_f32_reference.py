"""Budget validation runs without a GPU or materialized model files."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from make_tiny_dory import tiny_dory


class F32ReferencePlan(unittest.TestCase):
    def test_incremental_guard_mock(self):
        compiler = os.environ.get("CC") or shutil.which("cc")
        if not compiler:
            self.skipTest("native C compiler unavailable; incremental guard not checked")
        with tempfile.TemporaryDirectory(prefix="dory-f32-guard-") as tmp:
            exe = Path(tmp) / ("guard.exe" if os.name == "nt" else "guard")
            build = subprocess.run([compiler, "-O2", "-std=c11", "-D_GNU_SOURCE",
                                    "-D_FILE_OFFSET_BITS=64", "-Wno-unknown-pragmas",
                                    "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                                    "-Wno-unused-function", "-Wno-misleading-indentation",
                                    "-Wno-unused-parameter", "-I", str(ROOT),
                                    str(ROOT / "tests/dory_f32_guard_harness.c"),
                                    "-o", str(exe), "-lm"], capture_output=True)
            self.assertEqual(build.returncode, 0, build.stderr.decode(errors="replace"))
            result = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            self.assertIn("no premature upload", result.stdout)

    def test_native_metadata_budget(self):
        compiler = os.environ.get("CC") or shutil.which("cc")
        if not compiler:
            self.skipTest("native C compiler unavailable; F32 reference budget not checked")
        with tempfile.TemporaryDirectory(prefix="dory-f32-plan-") as tmp:
            tmp = Path(tmp)
            model = tmp / "tiny.gguf"
            tiny_dory(model)
            exe = tmp / ("plan.exe" if os.name == "nt" else "plan")
            # Planning is serial; runtime headers also carry optional OpenMP pragmas.
            build = subprocess.run([compiler, "-O2", "-std=c11", "-D_GNU_SOURCE",
                            "-D_FILE_OFFSET_BITS=64", "-Wno-unknown-pragmas",
                            "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                            "-Wno-unused-function", "-Wno-misleading-indentation",
                            "-Wno-unused-parameter", "-I", str(ROOT),
                            str(ROOT / "tests/dory_f32_plan_harness.c"),
                            "-o", str(exe), "-lm"], capture_output=True)
            self.assertEqual(build.returncode, 0, build.stderr.decode(errors="replace"))
            result = subprocess.run([str(exe), str(model)], check=True, capture_output=True, text=True)
            self.assertIn("cases=72", result.stdout)
            self.assertIn("no GPU allocations", result.stdout)


if __name__ == "__main__":
    unittest.main()
