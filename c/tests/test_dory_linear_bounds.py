"""Arithmetic scenario tests, never a measured hardware qualification."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from dory_linear_bounds import analyze


def evidence():
    qpc = dict(tokens=4, logical_matrix_bytes_total=400,
               f32_linear_reference=True, execution="resident", output_projection_calls=1,
               loops=2, cache="per_loop", context=16)
    return dict(passed=True, performance=[
        dict(reference=True, prefill=True, batch=4, qpc=qpc),
        dict(reference=False, prefill=True, batch=4, qpc=dict(tokens_per_second=10))])


class LinearBounds(unittest.TestCase):
    def test_conventional_flop_accounting_and_explicit_limits(self):
        result = analyze(evidence(), 10, 1)
        self.assertEqual(result["nominal_fp32_peak_flops_s"], 20e9)
        row = result["rows"][0]
        self.assertEqual(row["conventional_dense_linear_flops"], 200)
        self.assertEqual(row["conventional_dense_linear_flops_per_token"], 50)
        self.assertEqual(row["optimistic_linear_only_tok_s_at_nominal_peak"], 4e8)
        self.assertFalse(result["diminishing_returns_established"])
        self.assertFalse(result["unconstrained_gpu_reference_qualified"])

    def test_invalid_inputs_refused(self):
        for cores, clock in ((0, 1), (True, 1), (10, 0), (10, float("nan"))):
            with self.subTest(cores=cores, clock=clock), self.assertRaises(ValueError):
                analyze(evidence(), cores, clock)
        for field, value in (("logical_matrix_bytes_total", 399), ("tokens", 0),
                             ("f32_linear_reference", False), ("output_projection_calls", 4)):
            data = evidence()
            data["performance"][0]["qpc"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                analyze(data, 10, 1)

    def test_inconsistent_repeated_shape_refused(self):
        data = evidence()
        duplicate = copy.deepcopy(data["performance"][0])
        duplicate["qpc"]["logical_matrix_bytes_total"] += 4
        data["performance"].append(duplicate)
        with self.assertRaisesRegex(ValueError, "accounting changed"):
            analyze(data, 10, 1)
