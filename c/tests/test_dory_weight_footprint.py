"""Storage/probe arithmetic only; GPU residency is not inferred by these tests."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from dory_weight_footprint import probe_samples, storage_requests


class WeightFootprint(unittest.TestCase):
    def test_native_embedding_and_word_padded_linear_rows(self):
        requests, plan = storage_requests([
            dict(name="token_embd.weight", dims=[256, 2], nbytes=1024),
            dict(name="blk.0.attn_q.weight", dims=[256, 2], nbytes=420),
            dict(name="output_scale", dims=[2], nbytes=8)])
        self.assertEqual(plan, dict(matrix_tensors=2, linear_bytes=2048, embedding_bytes=1024))
        self.assertEqual(requests["packed"][424], 1)
        self.assertEqual(requests["f32_individual"][2048], 1)
        self.assertEqual(requests["f32_individual"][1024], 1)

    def test_invalid_storage_refused(self):
        with self.assertRaises(ValueError):
            storage_requests([])
        with self.assertRaises(ValueError):
            storage_requests([dict(name="token_embd.weight", dims=[2, 3], nbytes=5)])

    def test_probe_limits_not_single_large_allocation(self):
        self.assertEqual(probe_samples(1, 24 << 20, 8, 64), 64)
        self.assertEqual(probe_samples(1 << 30, 24 << 20, 8, 64), 8)
        self.assertEqual(probe_samples(1 << 20, 24 << 20, 8, 64), 24)
        with self.assertRaises(ValueError):
            probe_samples(0, 24 << 20, 8, 64)
