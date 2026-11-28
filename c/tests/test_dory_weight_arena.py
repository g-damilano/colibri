"""Metadata-driven arena planning and ownership tests using CPU CUDA mocks."""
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
from gguf_reader import GGUFReader


class WeightArena(unittest.TestCase):
    def test_bf16_fixture_and_mocked_native_ownership(self):
        compiler = os.environ.get("CC") or shutil.which("cc")
        if not compiler:
            self.skipTest("native C compiler unavailable")
        with tempfile.TemporaryDirectory(prefix="dory-arena-plan-") as tmp:
            tmp = Path(tmp)
            fixture = tmp / "bf16.gguf"
            tiny_dory(fixture, geometry=(32, 64, 4, 1, 8, 32), matrix_type=30)
            with GGUFReader(str(fixture)) as model:
                self.assertTrue(all(t["ggml_type"] == (30 if len(t["dims"]) == 2 else 0)
                                    for t in model.tensors))
            exe = tmp / ("arena.exe" if os.name == "nt" else "arena")
            build = subprocess.run([compiler, "-O2", "-std=c11", "-D_GNU_SOURCE",
                                    "-D_FILE_OFFSET_BITS=64", "-Wno-unknown-pragmas",
                                    "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
                                    "-Wno-unused-parameter", "-Wno-misleading-indentation",
                                    "-ffp-contract=off", "-I", str(ROOT),
                                    str(ROOT / "tests/dory_weight_arena_harness.c"),
                                    "-o", str(exe), "-lm"], capture_output=True)
            self.assertEqual(build.returncode, 0, build.stderr.decode(errors="replace"))
            result = subprocess.run([str(exe), str(fixture)], capture_output=True, text=True, check=True)
            self.assertIn("no GPU allocations", result.stdout)
            self.assertIn("ownership order", result.stdout)

    def test_fixture_rejects_invalid_geometry_and_storage(self):
        with tempfile.TemporaryDirectory(prefix="dory-arena-fixture-") as tmp:
            path = Path(tmp) / "invalid.gguf"
            with self.assertRaises(ValueError):
                tiny_dory(path, matrix_type=13)
            with self.assertRaises(ValueError):
                tiny_dory(path, geometry=(8, 16, 3, 2, 8, 32))
