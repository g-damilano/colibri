"""Counter summaries must reject missing or invalid evidence."""
import csv
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from dory_ncu_run import METRICS, application_results, parse_metrics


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
    def test_complete_report_and_thousands_separator(self):
        kernels = parse_metrics(report())
        self.assertEqual(len(kernels), 1)
        self.assertEqual(kernels[0]["metrics"][METRICS[0]]["value"], 1024)
        self.assertEqual(kernels[0]["grid"], "(32, 1, 1)")

    def test_missing_counter_rejected(self):
        with self.assertRaises(ValueError):
            parse_metrics(report(METRICS[:-1]))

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

    def test_application_json_ignores_profiler_messages(self):
        self.assertEqual(application_results(
            '==PROF== pass 1\n{"loops":4,"final_logits_fnv1a64":"abc"}\n'),
            [{"loops": 4, "final_logits_fnv1a64": "abc"}])


if __name__ == "__main__":
    unittest.main()
