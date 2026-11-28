"""Acceptance orchestration must stop on failures, never skip failed gates."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import dory_backend_accept as runner


class BackendAcceptance(unittest.TestCase):
    def execute(self, fail=False, missing_prefix=False, selection="1", arena_selection="default",
                packed_selection="default", serial_selection="default", cpu_selection="default"):
        with tempfile.TemporaryDirectory(prefix="dory-backend-mock-") as tmp:
            tmp = Path(tmp)
            for name in ("coli_cuda.dll", "dory_final.exe", "prefix_cuda_final.exe",
                         "dory_activity_profile.exe"):
                (tmp / name).write_text("mock artifact")
            calls = []
            args = ["accept", "--engine-dir", str(tmp), "--model", str(tmp / "model"),
                    "--snapshot", str(tmp / "snapshot"), "--collector", str(tmp / "collector"),
                    "--scratch", str(tmp / "private"), "--out", str(tmp / "result.json"),
                    "--attention-fused", selection, "--weight-arena", arena_selection,
                    "--packed-decode", packed_selection, "--serial-packed", serial_selection,
                    "--cpu-radix", cpu_selection]

            def run(command, **kwargs):
                calls.append(command)
                if selection == "default":
                    self.assertNotIn("COLI_CUDA_DORY_ATTN_FUSED", kwargs["env"])
                else:
                    self.assertEqual(kwargs["env"]["COLI_CUDA_DORY_ATTN_FUSED"], selection)
                if arena_selection == "default":
                    self.assertNotIn("DORY_CUDA_WEIGHT_ARENA", kwargs["env"])
                else:
                    self.assertEqual(kwargs["env"]["DORY_CUDA_WEIGHT_ARENA"], arena_selection)
                if packed_selection == "default":
                    self.assertNotIn("COLI_CUDA_BD_FLOAT_PACKED", kwargs["env"])
                else:
                    self.assertEqual(kwargs["env"]["COLI_CUDA_BD_FLOAT_PACKED"], packed_selection)
                for key, value in (("COLI_CUDA_BD_FLOAT_PACKED_DECODE", serial_selection),
                                   ("DORY_CPU_SAMPLE_RADIX", cpu_selection)):
                    if value == "default":
                        self.assertNotIn(key, kwargs["env"])
                    else:
                        self.assertEqual(kwargs["env"][key], value)
                self.assertNotIn("DORY_ACTIVITY_DLL", kwargs["env"])
                text = ""
                if "--out" in command:
                    Path(command[command.index("--out") + 1]).write_text('{"passed":true}')
                elif "prefix_cuda_final.exe" in command[0]:
                    count = 2 if "--long-window" in command else 8
                    if missing_prefix:
                        count = 1
                    text = "PASS prefix loops=4 cache=per_loop cuda=1 case\n" * count
                return subprocess.CompletedProcess(command, 1 if fail else 0, text.encode(), b"")

            with patch.object(sys, "argv", args), patch.object(runner.subprocess, "run", side_effect=run):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "no fallback"):
                        runner.main()
                elif missing_prefix:
                    with self.assertRaisesRegex(ValueError, "missing prefix cases"):
                        runner.main()
                else:
                    runner.main()
            return json.loads((tmp / "result.json").read_text()), calls

    def test_all_gates_serial_and_explicit_selection(self):
        result, calls = self.execute()
        self.assertTrue(result["passed"])
        self.assertEqual(len(calls), 7)
        self.assertIn("--qualify-tools", calls[1])
        self.assertEqual([r["prefix_cases_passed"] for r in result["tasks"] if "prefix_cases_passed" in r],
                         [8, 2])

    def test_failed_child_stops_all_later_work(self):
        result, calls = self.execute(fail=True)
        self.assertFalse(result["passed"])
        self.assertEqual(len(calls), 1)

    def test_missing_prefix_case_is_not_a_pass(self):
        result, calls = self.execute(missing_prefix=True)
        self.assertFalse(result["passed"])
        self.assertEqual(len(calls), 5)

    def test_default_gate_unsets_inherited_override(self):
        with patch.dict(os.environ, {"COLI_CUDA_DORY_ATTN_FUSED": "1", "DORY_CUDA_WEIGHT_ARENA": "1",
                                     "COLI_CUDA_BD_FLOAT_PACKED": "1",
                                     "COLI_CUDA_BD_FLOAT_PACKED_DECODE": "1",
                                     "DORY_CPU_SAMPLE_RADIX": "1"}):
            result, calls = self.execute(selection="default")
        self.assertTrue(result["passed"])
        self.assertEqual(result["attention_fused_selection"], "default")
        command = calls[-1]
        self.assertEqual(command[command.index("--attention-fused") + 1], "default")

    def test_weight_arena_selection_forwarded(self):
        result, calls = self.execute(arena_selection="1")
        self.assertTrue(result["passed"])
        self.assertEqual(result["weight_arena_selection"], "1")
        command = calls[-1]
        self.assertEqual(command[command.index("--weight-arena") + 1], "1")

    def test_packed_decoder_selection_forwarded(self):
        result, calls = self.execute(packed_selection="1")
        self.assertTrue(result["passed"])
        self.assertEqual(result["packed_decode_selection"], "1")
        command = calls[-1]
        self.assertEqual(command[command.index("--packed-decode") + 1], "1")

    def test_serial_and_sampler_modes_are_explicit(self):
        result, calls = self.execute(serial_selection="1", cpu_selection="1")
        self.assertTrue(result["passed"])
        self.assertEqual(result["serial_packed_selection"], "1")
        self.assertEqual(result["cpu_radix_selection"], "1")
        command = calls[-1]
        self.assertEqual(command[command.index("--serial-packed") + 1], "1")
