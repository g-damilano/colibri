"""Stage-2 contract tests; no checkpoint download or inference dependencies."""
import copy
import json
import unittest
from pathlib import Path

from dory_schema import dory_config
from gguf_reader import GGUFError


class DoryContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[2] / "docs/experiments/dory-native/inventory.json"
        data = json.loads(source.read_text(encoding="utf-8"))
        cls.meta = data["metadata"]
        cls.tensors = {t["name"]: t for t in data["tensors"]}

    def test_actual_checkpoint(self):
        cfg, layers = dory_config(self.meta, self.tensors)
        self.assertEqual(layers, 72)
        self.assertEqual(len(self.tensors), 507)
        self.assertEqual(cfg["num_loops"], 4)
        self.assertEqual(cfg["head_dim"] * cfg["num_attention_heads"], 4096)
        self.assertEqual(cfg["hidden_size"], 2560)

    def test_invalid_metadata(self):
        for key, value in {
            "num_loops": 0, "input_layer_count": 8, "init_std": float("nan"),
            "gate_init": -1, "rope.profile": [1],
            "layer_pattern": "S" * 72, "recurrent_kv_cache_mode": "shared",
            "attention.head_count_kv": 3, "attention.value_length": 128,
            "rope.dimension_count": 128, "context_length": True,
        }.items():
            with self.subTest(key=key), self.assertRaises(GGUFError):
                dory_config(dict(self.meta, **{"dory." + key: value}), self.tensors)

    def test_missing_tensor(self):
        for name in self.tensors:
            tensors = dict(self.tensors)
            del tensors[name]
            with self.subTest(name=name), self.assertRaises(GGUFError):
                dory_config(self.meta, tensors)

    def test_wrong_shape_type_and_extra(self):
        tensors = copy.deepcopy(self.tensors)
        tensors["blk.0.attn_q.weight"]["dims"] = [2560, 2560]
        with self.assertRaises(GGUFError):
            dory_config(self.meta, tensors)
        tensors = copy.deepcopy(self.tensors)
        tensors["output_scale.weight"]["ggml_type"] = 24
        with self.assertRaises(GGUFError):
            dory_config(self.meta, tensors)
        with self.assertRaises(GGUFError):
            dory_config(self.meta, dict(self.tensors, unexpected={}))


if __name__ == "__main__":
    unittest.main()
