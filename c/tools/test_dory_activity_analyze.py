import json
from pathlib import Path
import tempfile
import unittest
from dory_activity_analyze import union_ns, analyze, category

class Intervals(unittest.TestCase):
    def test_fused_attention_group(self):
        self.assertEqual(category("_Z27dory_attention_fused_kernelPKf"), "attention")

    def test_union(self):
        self.assertEqual(union_ns([]), 0)
        self.assertEqual(union_ns([(3, 9), (0, 4), (2, 5), (11, 13), (13, 14)]), 12)
        with self.assertRaises(ValueError):
            union_ns([(3, 2)])

    def test_overlap_and_roi(self):
        rows = [{"type": "begin", "timestamp": 100},
                {"type": "kernel", "start": 90, "end": 180, "name": "bd_gemv_f_k"},
                {"type": "kernel", "start": 150, "end": 220, "name": "dory_scores_kernel"},
                {"type": "runtime", "start": 105, "end": 125, "name": "cudaLaunchKernel"},
                {"type": "driver", "start": 110, "end": 120, "name": "cuLaunchKernel"},
                {"type": "end", "timestamp": 250, "dropped": 0, "errors": 0}]
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"trace.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows))
            r = analyze(p)
            self.assertEqual(r["kernel_count"], 2)
            self.assertEqual(r["kernel_active_union_ms"], 120/1e6)
            self.assertEqual(r["kernel_duration_sum_ms"], 150/1e6)
            self.assertEqual(r["runtime_launch_union_ms"], 20/1e6)
            rows[-1]["dropped"] = 1
            p.write_text("\n".join(json.dumps(r) for r in rows))
            with self.assertRaises(ValueError):
                analyze(p)
            p.write_text("\n".join(json.dumps(r) for r in rows[:-1]))
            with self.assertRaises(ValueError):
                analyze(p)
            rows[-1]["dropped"] = 0
            rows[1]["start"] = 0
            p.write_text("\n".join(json.dumps(r) for r in rows))
            with self.assertRaises(ValueError):
                analyze(p)

if __name__ == "__main__":
    unittest.main()
