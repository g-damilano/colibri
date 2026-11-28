import copy
import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from tools import dory_tokenizer_attribution as attribution


class AttributionTests(unittest.TestCase):
    def data(self):
        prep=dict(cases=[dict(id="short",utf8_bytes=125,ids=[1,2],
                             ids_u32le_sha256=attribution.baseline.ids_sha([1,2]))])
        rows=[dict(kind="profile",nsp=1000,rankbpe=0,ndig1=1,gpt2=0,deepseek=0,
                   kimi=0,o200k=1,tekken=2,nfc=0),
              dict(kind="encode",ordinal=0,input_bytes=125,ids=[1,2],guards_ok=True,
                   tok_struct_unchanged=True,final_live_requested_bytes=0,allocations=1,frees=1,
                   peak_live_requested_bytes=20,sites=[
                       dict(function="bpe_piece",line=289,allocations=1,frees=1,requested_bytes=20,
                            peak_live_requested_bytes=20,largest_request=20,
                            memcmp_calls=0,memcmp_requested_bytes=0)])]
        return prep,rows

    def test_default_deny_before_artifact_read(self):
        with patch.object(attribution.baseline,"digest") as digest:
            with self.assertRaisesRegex(ValueError,"authorization"):
                attribution.run("missing","missing","missing")
            digest.assert_not_called()

    def test_complete_vector_and_count_ownership_scope_rejection(self):
        prep,rows=self.data()
        self.assertIn("short",attribution.validate(rows,["short"],prep))
        changes=[
            (0,"rankbpe",1),(0,"tekken",1),(0,"nsp",999),
            (1,"ids",[2,1]),(1,"ids",[1]),(1,"input_bytes",124),
            (1,"ordinal",1),(1,"guards_ok",False),(1,"tok_struct_unchanged",False),
            (1,"final_live_requested_bytes",1),(1,"frees",0),(1,"allocations",2)]
        for index,key,value in changes:
            bad=copy.deepcopy(rows);bad[index][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                attribution.validate(bad,["short"],prep)
        for key,value in (("function","pretok_chunk"),("requested_bytes",-1),("frees",0),
                          ("largest_request",21),("peak_live_requested_bytes",21),("memcmp_calls",1.0)):
            bad=copy.deepcopy(rows);bad[1]["sites"][0][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                attribution.validate(bad,["short"],prep)

    @unittest.skipUnless(os.name=="nt","retained Windows untimed observer")
    def test_retained_observer_replay_and_ownership_failure_modes(self):
        root=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-tokenizer-attribution-v1")
        if not (root/"attribution.private.json").exists():self.skipTest("untimed observation unavailable")
        receipt=json.loads((root/"attribution.private.json").read_text(encoding="utf-8"))
        self.assertTrue(receipt["passed"])
        attribution.reference.files_ok(receipt["inputs"])
        self.assertEqual(attribution.baseline.digest(root/"attribution.exe"),receipt["observer_sha256"])
        prep_path=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-cpu-tokenizer-baseline-v2\preparation.private.json")
        prep=json.loads(prep_path.read_text(encoding="utf-8"))
        order=[c["id"] for c in prep["cases"]]
        for tag,names in (("forward",order),("reverse",order[::-1])):
            rows=[json.loads(line) for line in (root/(tag+".stdout.private")).read_text().splitlines()]
            self.assertEqual(attribution.validate(rows,names,prep),receipt["cases"])
        # No encoder calls: malformed ownership self-tests exit before tok_load.
        for flag,message in (("--reject-unowned-free","unowned/double"),("--reject-live-boundary","boundary"),
                             ("--reject-calloc","calloc"),("--reject-realloc","realloc")):
            p=subprocess.run([str(root/"attribution.exe"),flag],capture_output=True,timeout=3,
                             creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(p.returncode,2)
            self.assertIn(message.encode(),p.stderr)
            self.assertEqual(p.stdout,b"")
