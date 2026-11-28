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
    def execute(self, mismatch=False, failed=False, resume=False, corrupt=False,
                selector="COLI_CUDA_DORY_ATTN_FUSED"):
        with tempfile.TemporaryDirectory(prefix="dory-context-mock-") as tmp:
            tmp = Path(tmp)
            for name in ("baseline", "candidate", "coli_cuda.dll", "model"):
                (tmp / name).write_text("mock artifact")
            args = ["context-run", "--baseline", str(tmp / "baseline"),
                    "--candidate", str(tmp / "candidate"), "--model", str(tmp / "model"),
                    "--scratch", str(tmp / "private"), "--out", str(tmp / "result.json"),
                    "--tokens", "1", "--repeats", "4", "--selector", selector]
            modes = []

            def run(command, **kwargs):
                mode = kwargs["env"][selector]
                other = "DORY_CUDA_WEIGHT_ARENA" if selector == "COLI_CUDA_DORY_ATTN_FUSED" else "COLI_CUDA_DORY_ATTN_FUSED"
                self.assertNotIn(other, kwargs["env"])
                modes.append(mode)
                self.assertIn("--last-logits-out", command)
                self.assertNotIn("--logits-out", command)
                self.assertEqual(kwargs["env"]["COLI_CUDA_F32T"], "0")
                self.assertNotIn("DORY_ACTIVITY_DLL", kwargs["env"])
                Path(command[-1]).write_bytes(b"different" if mismatch and mode == "1" else b"identical")
                qpc = {"execution": "resident", "output_projection_calls": 1,
                       "tokens_per_second": 110 if mode == "1" else 100,
                       "gpu_weight_arena": selector == "DORY_CUDA_WEIGHT_ARENA" and mode == "1"}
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
                    if resume:
                        before = len(modes)
                        sys.argv.append("--resume")
                        if corrupt:
                            (tmp / "private/1-0-baseline.f32").write_bytes(b"corrupt")
                            with self.assertRaisesRegex(ValueError, "artifact changed"):
                                runner.main()
                        else:
                            runner.main()
                        self.assertEqual(len(modes), before)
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

    def test_resume_does_not_repeat_completed_work(self):
        result, modes = self.execute(resume=True)
        self.assertTrue(result["passed"])
        self.assertTrue(result["resumed_after_interruption"])
        self.assertEqual(len(modes), 8)

    def test_resume_refuses_changed_complete_vector(self):
        _, modes = self.execute(resume=True, corrupt=True)
        self.assertEqual(len(modes), 8)

    def test_arena_selector_does_not_change_attention_control(self):
        result, modes = self.execute(selector="DORY_CUDA_WEIGHT_ARENA")
        self.assertTrue(result["passed"])
        self.assertEqual(result["selector"], "DORY_CUDA_WEIGHT_ARENA")
        self.assertEqual(len(modes), 8)
