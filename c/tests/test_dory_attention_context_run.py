"""Mocked benchmark integrity checks; no CUDA or real model execution."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import dory_attention_context_run as runner


class ContextBenchmark(unittest.TestCase):
    def execute(self, mismatch=False, failed=False):
        with tempfile.TemporaryDirectory(prefix="dory-context-mock-") as tmp:
            tmp = Path(tmp)
            for name in ("baseline", "candidate", "coli_cuda.dll", "model"):
                (tmp / name).write_text("mock artifact")
            args = ["context-run", "--baseline", str(tmp / "baseline"),
                    "--candidate", str(tmp / "candidate"), "--model", str(tmp / "model"),
                    "--scratch", str(tmp / "private"), "--out", str(tmp / "result.json"),
                    "--tokens", "1", "--repeats", "4"]
            modes = []

            def run(command, **kwargs):
                mode = kwargs["env"]["COLI_CUDA_DORY_ATTN_FUSED"]
                modes.append(mode)
                self.assertIn("--last-logits-out", command)
                self.assertNotIn("--logits-out", command)
                self.assertEqual(kwargs["env"]["COLI_CUDA_F32T"], "0")
                self.assertNotIn("DORY_ACTIVITY_DLL", kwargs["env"])
                Path(command[-1]).write_bytes(b"different" if mismatch and mode == "1" else b"identical")
                qpc = {"execution": "resident", "output_projection_calls": 1,
                       "tokens_per_second": 110 if mode == "1" else 100}
                return subprocess.CompletedProcess(command, 1 if failed else 0,
                                                   json.dumps(qpc).encode(), b"")

            with patch.object(sys, "argv", args), patch.object(runner.subprocess, "run", side_effect=run):
                if mismatch:
                    with self.assertRaisesRegex(ValueError, "complete final vectors changed"):
                        runner.main()
                elif failed:
                    with self.assertRaisesRegex(RuntimeError, "no fallback"):
                        runner.main()
                else:
                    runner.main()
            return json.loads((tmp / "result.json").read_text()), modes

    def test_alternating_order_and_post_roi_dump(self):
        result, modes = self.execute()
        self.assertTrue(result["passed"])
        self.assertEqual(modes, ["0", "1", "1", "0"] * 2)
        self.assertEqual(result["summary"][0]["baseline"], 100)
        self.assertEqual(result["summary"][0]["candidate"], 110)

    def test_complete_vector_mismatch_rejected(self):
        result, _ = self.execute(mismatch=True)
        self.assertFalse(result["passed"])
        self.assertIn("failed_bitwise_pair", result)

    def test_process_failure_not_a_valid_result(self):
        result, _ = self.execute(failed=True)
        self.assertFalse(result["passed"])
        self.assertEqual(result["failed_case"]["exit_code"], 1)
