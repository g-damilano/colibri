"""Artifact and observable parity checks for the sampled-turn experiment."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from dory_sampling_turn_run import signature, verify_build, verify_snapshot


class SamplingTurn(unittest.TestCase):
    def test_registry_snapshot_must_link_declared_weight_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "original.gguf"
            config = {"model_type": "dory",
                      "colibri_gguf": {"mode": "link", "source": str(model)}}
            (root / "config.json").write_text(json.dumps(config))
            verify_snapshot(root, model)
            with self.assertRaises(ValueError):
                verify_snapshot(root, root / "different.gguf")

    def test_wrong_probe_or_header_is_rejected_before_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine, dll, header = root / "engine", root / "coli_cuda.dll", root / "sample.h"
            for path, data in ((engine, b"candidate"), (dll, b"backend"),
                               (header, b"DORY_CPU_SAMPLE_RADIX")):
                path.write_bytes(data)
            digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
            manifest = {"artifact_sha256": {"engine": digest(engine), "coli_cuda.dll": digest(dll)},
                        "source_sha256": {"c/qwen36_sample.h": digest(header)}}
            verify_build(engine, manifest, header)
            engine.write_bytes(b"historical baseline")
            with self.assertRaises(ValueError):
                verify_build(engine, manifest, header)

    def test_parity_includes_count_and_stop_not_timing(self):
        a = {"text_sha256": "same", "stats": {"completion_tokens": 8, "prompt_tokens": 20,
                                              "length_limited": True}}
        b = {**a, "wall_seconds": 1.0}
        self.assertEqual(signature(a), signature(b))
        b["stats"] = {**a["stats"], "completion_tokens": 7}
        self.assertNotEqual(signature(a), signature(b))
