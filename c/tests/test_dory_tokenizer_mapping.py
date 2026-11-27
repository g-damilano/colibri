"""Importer mapping must not silently turn Dory's Pixtral into GPT-2."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from gguf_import import PRE_MODEL, pre_tokenizer


class DoryTokenizerMapping(unittest.TestCase):
    def test_pixtral_has_single_digit_tekken_split(self):
        pattern = pre_tokenizer("pixtral")["pretokenizers"][0]["pattern"]["Regex"]
        self.assertIn(r"\p{Lu}", pattern)
        self.assertIn(r"|\p{N}|", pattern)
        self.assertNotIn("(?i:", pattern)
        self.assertNotIn(r"\p{N}{1,3}", pattern)
        self.assertTrue(PRE_MODEL["pixtral"]["ignore_merges"])

    def test_existing_tekken_num3_remains_distinct(self):
        pattern = pre_tokenizer("tekken-num3")["pretokenizers"][0]["pattern"]["Regex"]
        self.assertIn(r"\p{N}{1,3}", pattern)
        self.assertNotIn(r"|\p{N}|", pattern)


if __name__ == "__main__":
    unittest.main()
