"""Metadata-only Dory desktop profiles leave the model geometry unchanged."""
import unittest
from types import SimpleNamespace
from family_registry import dory_runtime_settings, default_model_id


class DoryProfiles(unittest.TestCase):
    def test_default(self):
        self.assertEqual(dory_runtime_settings({}), {"loops": 4})

    def test_profiles(self):
        for loops in range(1, 5):
            config = {"colibri_dory": {"loops": loops}, "num_loops": 4}
            resolved = SimpleNamespace(descriptor=SimpleNamespace(id="dory"),
                                       family_config=config)
            self.assertEqual(default_model_id(resolved), f"dory-4b-q5_k_m-loops{loops}")
            self.assertEqual(config["num_loops"], 4)

    def test_invalid(self):
        for loops in (0, 5, True, "4", None):
            with self.assertRaises(ValueError):
                dory_runtime_settings({"colibri_dory": {"loops": loops}})


if __name__ == "__main__":
    unittest.main()
