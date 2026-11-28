"""Counter summaries must reject missing or invalid evidence."""
import csv
import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from dory_ncu_run import METRICS, application_results, parse_metrics, profiling_environment


def report(metrics=METRICS, value="1,024"):
    out = io.StringIO()
    out.write("==PROF== application replay\n")
    writer = csv.writer(out, quoting=csv.QUOTE_ALL)
    writer.writerow(("ID", "Kernel Name", "Grid Size", "Block Size",
                     "Metric Name", "Metric Unit", "Metric Value"))
    for metric in metrics:
        writer.writerow(("0", "bd_gemv_f_k<1>", "(32, 1, 1)", "(256, 1, 1)",
                         metric, "byte", value))
    return out.getvalue()


class CounterSummary(unittest.TestCase):
    def test_storage_attention_selectors_clear_inheritance_and_validate(self):
        with patch.dict(os.environ, {"DORY_CUDA_WEIGHT_ARENA": "1",
                                     "COLI_CUDA_DORY_ATTN_FUSED": "0",
                                     "COLI_CUDA_BD_FLOAT_PACKED": "1",
                                     "COLI_CUDA_BD_FLOAT_PACKED_DECODE": "1",
                                     "COLI_CUDA_F32T": "1"}):
            env = profiling_environment()
            self.assertNotIn("DORY_CUDA_WEIGHT_ARENA", env)
            self.assertNotIn("COLI_CUDA_DORY_ATTN_FUSED", env)
            self.assertNotIn("COLI_CUDA_BD_FLOAT_PACKED", env)
            self.assertNotIn("COLI_CUDA_BD_FLOAT_PACKED_DECODE", env)
            self.assertEqual(env["COLI_CUDA_F32T"], "0")
            selected = profiling_environment(weight_arena="1", attention_fused="0",
                                              packed_decode="1", serial_packed="1")
            self.assertEqual(selected["DORY_CUDA_WEIGHT_ARENA"], "1")
            self.assertEqual(selected["COLI_CUDA_DORY_ATTN_FUSED"], "0")
            self.assertEqual(selected["COLI_CUDA_BD_FLOAT_PACKED"], "1")
            self.assertEqual(selected["COLI_CUDA_BD_FLOAT_PACKED_DECODE"], "1")
            with self.assertRaises(ValueError):
                profiling_environment(weight_arena="bad")

    def test_complete_report_and_thousands_separator(self):
        kernels = parse_metrics(report())
        self.assertEqual(len(kernels), 1)
        self.assertEqual(kernels[0]["metrics"][METRICS[0]]["value"], 1024)
        self.assertEqual(kernels[0]["grid"], "(32, 1, 1)")

    def test_missing_counter_rejected(self):
        with self.assertRaises(ValueError):
            parse_metrics(report(METRICS[:-1]))

    def test_extra_metric_is_required_not_silently_dropped(self):
        metrics = (*METRICS, "smsp__warp_issue_stalled_barrier_per_warp_active.pct")
        self.assertIn(metrics[-1], parse_metrics(report(metrics), metrics=metrics)[0]["metrics"])
        with self.assertRaises(ValueError):
            parse_metrics(report(), metrics=metrics)

    def test_non_numeric_counter_rejected(self):
        for value in ("n/a", "nan", "inf", "-1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_metrics(report(value=value))

    def test_no_kernels_rejected(self):
        with self.assertRaises(ValueError):
            parse_metrics(report(()))

    def test_wide_raw_report_european_locale(self):
        out = io.StringIO()
        writer = csv.writer(out, quoting=csv.QUOTE_ALL)
        writer.writerow(("ID", "Kernel Name", *METRICS))
        writer.writerow(("", "", *("ns" for _ in METRICS)))
        writer.writerow(("0", "matrix<1>", *("26.432" for _ in METRICS)))
        kernel = parse_metrics(out.getvalue(), "eu")[0]
        self.assertEqual(kernel["metrics"][METRICS[0]], {"value": 26432, "unit": "ns"})
        out = out.getvalue().replace("26.432", "29,19")
        self.assertEqual(parse_metrics(out, "eu")[0]["metrics"][METRICS[0]]["value"], 29.19)

    def test_wide_report_retains_launch_resources(self):
        out = io.StringIO()
        writer = csv.writer(out, quoting=csv.QUOTE_ALL)
        writer.writerow(("ID", "Kernel Name", *METRICS, "launch__registers_per_thread"))
        writer.writerow(("", "", *("ns" for _ in METRICS), "register/thread"))
        writer.writerow(("0", "matrix<1>", *("1" for _ in METRICS), "40"))
        kernel = parse_metrics(out.getvalue())[0]
        self.assertEqual(kernel["resources"]["launch__registers_per_thread"],
                         {"value": 40, "unit": "register/thread"})

    def test_application_json_ignores_profiler_messages(self):
        self.assertEqual(application_results(
            '==PROF== pass 1\n{"loops":4,"final_logits_fnv1a64":"abc"}\n'),
            [{"loops": 4, "final_logits_fnv1a64": "abc"}])

    def test_profile_selection_is_explicit_without_mutating_parent(self):
        with patch.dict(os.environ, {"COLI_CUDA_BD_FLOAT_STATIC": "inherited",
                                     "COLI_CUDA_BD_FLOAT_SUMS": "inherited",
                                     "DORY_ACTIVITY_DLL": "subscriber",
                                     "DORY_ACTIVITY_OUT": "private",
                                     "DORY_CUDA_TIMING": "1"}):
            self.assertEqual(profiling_environment()["COLI_CUDA_BD_FLOAT_STATIC"], "0")
            self.assertEqual(profiling_environment(True)["COLI_CUDA_BD_FLOAT_STATIC"], "1")
            self.assertEqual(profiling_environment()["COLI_CUDA_BD_FLOAT_SUMS"], "0")
            self.assertEqual(profiling_environment(input_sums="1")["COLI_CUDA_BD_FLOAT_SUMS"], "1")
            self.assertNotIn("COLI_CUDA_BD_FLOAT_SUMS", profiling_environment(input_sums="default"))
            env = profiling_environment(default_format=True)
            self.assertNotIn("COLI_CUDA_BD_FLOAT_STATIC", env)
            self.assertNotIn("DORY_ACTIVITY_DLL", env)
            self.assertNotIn("DORY_ACTIVITY_OUT", env)
            self.assertEqual(env["DORY_CUDA_TIMING"], "0")
            self.assertEqual(os.environ["COLI_CUDA_BD_FLOAT_STATIC"], "inherited")
            self.assertEqual(os.environ["COLI_CUDA_BD_FLOAT_SUMS"], "inherited")
            self.assertEqual(os.environ["DORY_ACTIVITY_DLL"], "subscriber")


if __name__ == "__main__":
    unittest.main()
