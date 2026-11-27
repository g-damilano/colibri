"""Dory's opt-in thinking must not change other models' existing UI setting."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import unittest


class DoryReasoning(unittest.TestCase):
    def test_model_specific_toggle(self):
        node = os.environ.get("COLI_TEST_NODE") or shutil.which("node")
        if not node:
            self.skipTest("Node is needed only for this UI JavaScript regression")
        text = (Path(__file__).resolve().parents[2] / "ui/index.html").read_text(encoding="utf-8")
        helpers = "\n".join(re.findall(r"^function (?:reasonEnabled|setReasonEnabled)\([^\n]+", text, re.M))
        self.assertEqual(len(helpers.splitlines()), 2)
        script = """
const assert=require('node:assert/strict');
let model='qwen-colibri', ST={reason:true};
""" + helpers + """
assert.equal(reasonEnabled(),true);
model='dory-4b-q5_k_m-loops1';
assert.equal(reasonEnabled(),false);
setReasonEnabled(true);
assert.equal(reasonEnabled(),true);
assert.equal(ST.reason,true);
setReasonEnabled(false);
model='qwen-colibri';
assert.equal(reasonEnabled(),true);
setReasonEnabled(false);
assert.equal(ST.doryReason,false);
assert.equal(ST.reason,false);
model='dory-4b-q5_k_m-loops4';
assert.equal(reasonEnabled(),false);
"""
        subprocess.run([node, "-e", script], check=True, timeout=10, capture_output=True)


if __name__ == "__main__":
    unittest.main()
