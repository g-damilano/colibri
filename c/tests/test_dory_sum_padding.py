"""Layout proof for the diagnostic Q5_K sum cache, not CUDA numerical evidence."""
from pathlib import Path
import unittest


def x4(k):
    return k + (k >> 3)


def sum_offsets(row, unit, stride):
    base = 4 * (row * stride + x4(8 * unit) + 8)
    component = (unit >> 3) & 3
    return base + component, base + ((component + 1) & 3)


class InputSumPadding(unittest.TestCase):
    def test_existing_padding_definition(self):
        source = (Path(__file__).resolve().parents[1] / "cuda_bd.cuh").read_text(encoding="utf-8")
        self.assertRegex(source, r"bd_x4\(int k\)\s*\{\s*return k \+ \(k >> 3\);\s*\}")

    def test_sums_never_alias_inputs_rows_or_each_other(self):
        for inputs in (256, 512, 1024, 2560, 4096, 7168, 16384):
            units, stride = inputs // 32, x4(inputs // 4) + 1
            for rows in range(1, 5):
                with self.subTest(inputs=inputs, rows=rows):
                    live = {4 * (r * stride + x4(k)) + c
                            for r in range(rows) for k in range(inputs // 4) for c in range(4)}
                    sums = [offset for r in range(rows) for u in range(units)
                            for offset in sum_offsets(r, u, stride)]
                    self.assertEqual(len(set(sums)), rows * units * 2)
                    self.assertFalse(live.intersection(sums))
                    self.assertLess(max(sums), rows * stride * 4)
                    self.assertGreaterEqual(min(sums), 0)

    def test_scalar_sum_loads_use_distinct_banks_per_warp(self):
        for inputs in (256, 512, 1024, 2560, 4096, 7168, 16384):
            units, stride = inputs // 32, x4(inputs // 4) + 1
            for row in range(4):
                for first in range(0, units, 32):
                    offsets = [sum_offsets(row, u, stride) for u in range(first, min(first + 32, units))]
                    for component in range(2):
                        banks = [pair[component] % 32 for pair in offsets]
                        self.assertEqual(len(set(banks)), len(banks))


if __name__ == "__main__":
    unittest.main()
