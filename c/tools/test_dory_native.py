"""Native parser/error-path gates using a generated fixture, never real weights."""
import argparse
import hashlib
import math
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from make_tiny_dory import tiny_dory

ENGINE = None


class NativeDory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="dory-test-")
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.model = self.folder / "tiny.gguf"
        self.out = self.folder / "out.f32"
        tiny_dory(self.model)

    def run_engine(self, loops="2", cache="per_loop", tokens=("1", "2", "3")):
        return subprocess.run([str(ENGINE), str(self.model), str(self.out),
                               loops, cache, *tokens], capture_output=True, timeout=20)

    def test_finite_forward_preserves_source(self):
        before = hashlib.sha256(self.model.read_bytes()).hexdigest()
        result = self.run_engine()
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        values = struct.unpack("<96f", self.out.read_bytes())
        self.assertTrue(all(math.isfinite(v) for v in values))
        self.assertEqual(before, hashlib.sha256(self.model.read_bytes()).hexdigest())

    def test_bad_depth_and_cache(self):
        for loops in ("0", "5", "-1", "not-an-int"):
            with self.subTest(loops=loops):
                self.assertNotEqual(self.run_engine(loops=loops).returncode, 0)
        self.assertNotEqual(self.run_engine(cache="invalid").returncode, 0)

    def test_bad_tokens(self):
        for token in ("-1", "32", "nan", "2147483648"):
            with self.subTest(token=token):
                self.assertNotEqual(self.run_engine(tokens=(token,)).returncode, 0)

    def test_cuda_request_does_not_fall_back_to_cpu(self):
        result = subprocess.run([str(ENGINE), str(self.model), str(self.out),
                                 "2", "per_loop", "--cuda", "1"],
                                env=dict(os.environ, GQ_EXACT="0"),
                                capture_output=True, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.out.exists())
        self.assertNotIn(b"position=", result.stdout)

    def test_wrong_tensor_shape(self):
        data = bytearray(self.model.read_bytes())
        name = b"blk.0.attn_q.weight"
        offset = data.index(struct.pack("<Q", len(name)) + name) + 8 + len(name) + 4
        struct.pack_into("<Q", data, offset, 9)
        self.model.write_bytes(data)
        result = self.run_engine()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"shape", result.stderr)

    def test_non_finite_metadata(self):
        data = bytearray(self.model.read_bytes())
        name = b"dory.init_std"
        offset = data.index(struct.pack("<Q", len(name)) + name) + 8 + len(name) + 4
        struct.pack_into("<f", data, offset, float("nan"))
        self.model.write_bytes(data)
        result = self.run_engine()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"init_std", result.stderr)

    def test_context_capacity(self):
        data = bytearray(self.model.read_bytes())
        name = b"dory.context_length"
        offset = data.index(struct.pack("<Q", len(name)) + name) + 8 + len(name) + 4
        struct.pack_into("<I", data, offset, 1)
        self.model.write_bytes(data)
        result = self.run_engine()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"capacity", result.stderr)

    def test_truncated_file(self):
        self.model.write_bytes(self.model.read_bytes()[:-200])
        result = self.run_engine()
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path, required=True)
    args, rest = parser.parse_known_args()
    ENGINE = args.engine.resolve()
    unittest.main(argv=["test_dory_native", *rest])
