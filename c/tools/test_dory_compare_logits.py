import tempfile
import unittest
from pathlib import Path

import numpy as np

from dory_compare_logits import compare


class LogitComparison(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.a, self.b = [Path(self.tmp.name) / name for name in ("native.f32", "ref.f32")]

    def write(self, a, b):
        np.asarray(a, dtype="<f4").tofile(self.a)
        np.asarray(b, dtype="<f4").tofile(self.b)

    def test_independent_equal_vectors(self):
        self.write([1, 2, 3, 4], [1, 2, 3, 4])
        rows = compare(self.a, self.b, 2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["rmse"], 0)
        self.assertAlmostEqual(rows[0]["cosine_similarity"], 1)

    def test_does_not_hide_non_top_error(self):
        self.write([1, 10], [-1, 10])
        row = compare(self.a, self.b, 2)[0]
        self.assertEqual(row["native_top"], row["reference_top"])
        self.assertEqual(row["max_absolute_error"], 2)
        self.assertGreater(row["rmse"], 1)

    def test_rejects_same_file(self):
        self.write([1, 2], [1, 2])
        with self.assertRaises(ValueError):
            compare(self.a, self.a, 2)

    def test_rejects_partial_element(self):
        self.write([1, 2], [1, 2])
        with self.a.open("ab") as out:
            out.write(b"x")
        with self.assertRaises(ValueError):
            compare(self.a, self.b, 2)

    def test_rejects_bad_vectors(self):
        for a, b in (([], []), ([1], [1]), ([1, 2], [1, 2, 3, 4]),
                     ([1, np.nan], [1, 2]), ([1, 2], [np.inf, 2]),
                     ([0, 0], [1, 2])):
            self.write(a, b)
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                compare(self.a, self.b, 2)


if __name__ == "__main__":
    unittest.main()
