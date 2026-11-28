import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import dory_tokenizer_baseline as baseline


class TokenizerBaselineTests(unittest.TestCase):
    def test_default_deny_before_any_input_read(self):
        with patch.object(baseline,"digest") as digest:
            with self.assertRaisesRegex(ValueError,"authorization"):
                baseline.prepare("missing","missing","missing","missing")
            digest.assert_not_called()

    @unittest.skipUnless(os.name=="nt","Windows native preparation")
    def test_wrong_tokenizer_refused_before_directory_or_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"tokenizer.json").write_bytes(b"wrong")
            with patch.object(baseline,"run_leaf") as run, \
                    self.assertRaisesRegex(ValueError,"serving tokenizer"):
                baseline.prepare("gcc",root,"python",root/"out",authorized=True)
            run.assert_not_called()
            self.assertFalse((root/"out").exists())

    def test_actual_renderer_UTF8_lengths_roles_and_no_hidden_normalization(self):
        rows=baseline.cases()
        self.assertEqual(len(rows),6)
        self.assertEqual([r["id"] for r in rows if r["role"]=="screen"],["short","long"])
        self.assertTrue(all(r["bytes"]==len(r["text"].encode("utf-8")) for r in rows))
        unicode=next(r for r in rows if r["id"]=="unicode")
        self.assertIn("café cafe\u0301",unicode["text"])
        self.assertIn("<|im_start|>user\n",unicode["text"])
        self.assertEqual(next(r for r in rows if r["id"]=="empty")["text"],"")
        self.assertTrue(all(r["bytes"]+64<=65536 for r in rows))
        self.assertEqual(rows,baseline.cases())

    def test_complete_token_ID_hashing_is_order_and_value_sensitive(self):
        self.assertNotEqual(baseline.ids_sha([1,2]),baseline.ids_sha([2,1]))
        self.assertNotEqual(baseline.ids_sha([1]),baseline.ids_sha([1,0]))
        self.assertEqual(len(baseline.ids_sha([])),64)
        for ids in ([True],[-1],[131072],[1.]):
            with self.subTest(ids=ids),self.assertRaises(ValueError):
                baseline.ids_sha(ids)

    def test_reference_plan_fixed_balanced_bounded_and_no_candidate(self):
        p=baseline.control_plan()
        self.assertEqual(p,baseline.control_plan())
        self.assertEqual([w["case"] for w in p["workers"]],["short","long","long","short"])
        self.assertEqual(p["max_total_encodes"],8224)
        self.assertEqual(p["max_native_starts"],4)
        for w in p["workers"]:
            self.assertEqual(len(w["schedule"]),8)
            self.assertEqual(w["warmup_encodes"],8)
            for epoch in ("early","late"):
                rows=[q for q in w["schedule"] if q["epoch"]==epoch]
                self.assertEqual(len(rows),4)
                self.assertEqual(sum(q["orientation"]=="ABBA" for q in rows),2)
                self.assertTrue(all(q["module"]=="reference" for q in rows))
        self.assertEqual(p["rr_max_absolute_reduction"],.02)
        self.assertEqual(p["rr_median_absolute_reduction"],.01)
        self.assertFalse(p["native_recorder_qualified"])
        self.assertFalse(p["execution_enabled"])
        self.assertFalse(p["candidate_timing_allowed"])
        self.assertFalse(p["model_inference_allowed"])

    def test_environment_does_not_inherit_compiler_search_overrides(self):
        with patch.dict(os.environ,CPATH="foreign",CFLAGS="-DTOK_NFC",SystemRoot="C:\\Windows"):
            env,removed=baseline.clean_environment(Path("C:/compiler/gcc.exe"))
        self.assertNotIn("CPATH",env)
        self.assertNotIn("CFLAGS",env)
        self.assertTrue({"CPATH","CFLAGS"}<=set(removed))
        self.assertNotIn("foreign",env["PATH"])

    def test_nonce_fence_precedes_executable_or_subprocess_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"request.json"
            path.write_text(json.dumps(dict(nonce="expected")),encoding="utf-8")
            with patch.object(baseline.sys,"stdin") as stdin,patch.object(baseline.subprocess,"run") as run:
                stdin.buffer=io.BytesIO(b"wrong\n")
                with self.assertRaisesRegex(ValueError,"fence"):
                    baseline.bootstrap(path)
                run.assert_not_called()

    def test_retained_actual_native_oracle_and_capacity_vectors_CPU_replay(self):
        root=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-cpu-tokenizer-baseline-v2")
        path=root/"preparation.private.json"
        if not path.exists():
            self.skipTest("private untimed preparation unavailable")
        receipt=json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(receipt["passed"])
        self.assertEqual(receipt["tokenizer_sha256"],baseline.TOKENIZER_SHA)
        self.assertEqual(receipt["native_starts"],24)
        self.assertEqual(receipt["reference_control_plan"],baseline.control_plan())
        self.assertTrue(all(baseline.digest(p)==h for p,h in receipt["files"].items()))
        expected={r["id"]:r["ids"] for r in receipt["cases"]}
        order=[r["id"] for r in receipt["cases"]]
        for run,keys in ((1,order),(2,list(reversed(order)))):
            lines=(root/f"native-{run}.stdout.private").read_text(encoding="ascii").splitlines()
            self.assertEqual({k:[int(x) for x in line.split()] for k,line in zip(keys,lines)},expected)
        oracle=json.loads((root/"oracle.stdout.private").read_text(encoding="utf-8"))
        self.assertEqual(oracle["rows"],expected)
        for case in receipt["cases"]:
            with self.subTest(case=case["id"]):
                self.assertEqual(baseline.ids_sha(case["ids"]),case["ids_u32le_sha256"])
                for i,cap in enumerate(case["capacity_checks"]):
                    row=json.loads((root/f"{case['id']}-capacity-{i}.stdout.private").read_text())
                    self.assertTrue(row["guard_ok"])
                    self.assertEqual(row["capacity"],cap)
                    self.assertEqual(row["ids"],case["ids"][:cap])
        for name in ("harness-macros","dory-source-macros"):
            macros=(root/(name+".stdout.private")).read_text(encoding="utf-8")
            self.assertNotIn("#define TOK_NFC",macros)
            self.assertIn("#define _FILE_OFFSET_BITS 64",macros)

    @unittest.skipUnless(os.name=="nt","Windows private Job")
    def test_actual_CPU_Job_timeout_releases_owned_handles(self):
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,"deadline"):
                baseline.run_leaf([sys.executable,"-c","import time;time.sleep(3)"],
                                  dict(os.environ),.25,Path(tmp),"timeout")
            for name in ("timeout.stdout.private","timeout.stderr.private"):
                path=Path(tmp)/name
                path.rename(path.with_suffix(".released"))
