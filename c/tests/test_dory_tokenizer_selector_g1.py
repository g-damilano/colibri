import copy
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

from tools import dory_tokenizer_selector_g1 as g1


class SelectorG1Tests(unittest.TestCase):
    def data(self):
        cases=[dict(id="x",text=b"ab",table=[(b"ab",5)],custom=False,frozen_ids=[5,6],
                    segments=[(1,0,2,0)])]
        rows=[dict(kind="trace",ordinal=0,index_bytes=1032,reference_hits=[[0,2,0]],selector_hits=[[0,2,0]])]
        rows.extend(dict(kind="ids",ordinal=0,capacity=c,ids=[5,6][:c],exact=True,guards_ok=True,
                         index_unchanged=True)for c in (66,0,1,2))
        rows.append(dict(kind="end",passed=True,live_indices=0))
        return cases,rows

    def test_default_deny_before_input_read(self):
        with patch.object(g1.baseline,"digest")as digest,self.assertRaisesRegex(ValueError,"authorization"):
            g1.run("missing","missing","missing","missing")
        digest.assert_not_called()

    def test_oracle_and_fixture_scope(self):
        fixtures=g1.fixtures()
        self.assertEqual(len(fixtures),76)
        for c in fixtures:
            self.assertEqual(g1.oracle(c["text"],c["table"]),
                             g1.model.scan(c["text"],c["table"],filtered=True)["segments"])
            self.assertEqual(g1.oracle(c["text"],c["table"]),
                             g1.model.scan(c["text"],c["table"])["segments"])
        self.assertEqual(g1.oracle(b"ab",[(b"ab",8),(b"ab",9)]),[(1,0,2,0)])
        self.assertEqual(g1.oracle(b"ab",[(b"a",8),(b"ab",9)]),[(1,0,1,0),(0,1,2,-1)])

    def test_binary_suite_preserves_explicit_lengths_order_ids(self):
        cases=[dict(text=b"\x00\xff",custom=True,table=[(b"",4),(b"\x00",5),(b"\x00",6)])]
        data=g1.suite_bytes(cases)
        self.assertEqual(data[:8],b"DGS1"+struct.pack("<I",1))
        self.assertEqual(struct.unpack_from("<III",data,8),(1,2,3))
        self.assertEqual(data[20:22],b"\x00\xff")
        self.assertEqual(data[22:],struct.pack("<II",0,4)+struct.pack("<II",1,5)+b"\x00"+
                         struct.pack("<II",1,6)+b"\x00")

    def test_validator_denies_wrong_hits_ids_guards_storage_capacity_and_cleanup(self):
        cases,rows=self.data();self.assertEqual(g1.validate(rows,cases)[0]["capacity_pairs"],4)
        for kind in ("hits","order","storage","IDs","capacity","guard","immutable","footer","drop","extra","frozen"):
            bad=copy.deepcopy(rows);cs=copy.deepcopy(cases)
            if kind=="hits":bad[0]["selector_hits"]=[]
            elif kind=="order":bad[0]["reference_hits"]=[[0,2,1]]
            elif kind=="storage":bad[0]["index_bytes"]+=4
            elif kind=="IDs":bad[1]["ids"]=[6,5]
            elif kind=="capacity":bad[2]["capacity"]=1
            elif kind=="guard":bad[1]["guards_ok"]=False
            elif kind=="immutable":bad[1]["index_unchanged"]=False
            elif kind=="footer":bad[-1]["live_indices"]=1
            elif kind=="drop":bad.pop(3)
            elif kind=="extra":bad.insert(-1,copy.deepcopy(bad[1]))
            else:cs[0]["frozen_ids"]=[6,5]
            with self.subTest(kind=kind),self.assertRaises(ValueError):g1.validate(bad,cs)

    def test_retained_native_suite_replay_without_new_execution(self):
        root=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-tokenizer-selector-g1-v1")
        if not(root/"g1.private.json").exists():self.skipTest("new native G1 receipt not yet collected")
        r=json.loads((root/"g1.private.json").read_text());self.assertTrue(r["passed"])
        g1.frozen.files_ok(r["bindings"]);g1.frozen.files_ok(r["files"])
        self.assertEqual(g1.baseline.digest(root/"selector-g1.exe"),r["executable_sha256"])
        old=root.parent/"dory-tokenizer-match-model-v1"
        table=[(bytes.fromhex(row["hex"]),row["id"])for row in
               [json.loads(line)for line in (old/"table.stdout.private").read_text().splitlines()]]
        identity=json.loads((root.parent/"dory-cpu-tokenizer-qpc-worker-v2/release-identity/identity.private.json").read_text())
        prep=g1.frozen.verify(identity);retained=Path(identity["preparation"]).parent
        cases=[dict(id=c["id"],text=(retained/(c["id"]+".utf8")).read_bytes(),table=table,
                    custom=False,frozen_ids=c["ids"])for c in prep["cases"]]+g1.fixtures()
        for c in cases:c["segments"]=g1.oracle(c["text"],c["table"])
        rows=[json.loads(line)for line in (root/"suite.stdout.private").read_text().splitlines()]
        self.assertEqual(g1.validate(rows,cases),r["results"])
        self.assertEqual(g1.suite_bytes(cases),(root/"suite.private.bin").read_bytes())
