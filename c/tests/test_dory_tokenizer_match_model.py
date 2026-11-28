import copy
import itertools
import json
from pathlib import Path
import random
import struct
import unittest
from unittest.mock import patch

from tools import dory_tokenizer_match_model as model


def independent_segments(text,table):
    """All occurrences then earliest-position/table-priority oracle."""
    segments=[];start=0
    while start<len(text):
        matches=[(j,k,len(s))for k,(s,_) in enumerate(table)if s
                 for j in range(start,len(text)-len(s)+1)if text[j:j+len(s)]==s]
        if not matches:
            segments.append((0,start,len(text),-1));break
        j,k,n=min(matches)
        if j>start:segments.append((0,start,j,-1))
        segments.append((1,j,j+n,k));start=j+n
    return segments


class MatchModelTests(unittest.TestCase):
    def check(self,text,table):
        expected=independent_segments(text,table)
        a=model.scan(text,table);b=model.scan(text,table,filtered=True)
        self.assertEqual(a["segments"],expected);self.assertEqual(b["segments"],expected)
        self.assertLessEqual(b["comparisons"],a["comparisons"])
        self.assertLessEqual(b["candidate_visits"],a["candidate_visits"])
        raw=model.encode_plan(b["segments"])
        self.assertEqual(raw[:4],b"DFB1")
        self.assertEqual(struct.unpack_from("<I",raw,4)[0],len(expected))
        self.assertEqual([struct.unpack_from("<iiii",raw,8+16*i)for i in range(len(expected))],expected)

    def test_default_deny_before_any_read(self):
        with patch.object(model.baseline,"digest") as digest,self.assertRaisesRegex(ValueError,"authorization"):
            model.run("missing","missing","missing")
        digest.assert_not_called()

    def test_adversarial_order_longest_ties_boundaries_and_raw_bytes(self):
        examples=[
            (b"",[(b"",0),(b"a",1)]),
            (b"plain",[]),
            (b"x<abc><ab><a>tail",[(b"<abc>",4),(b"<ab>",3),(b"<a>",2)]),
            (b"aaa",[(b"aa",1),(b"a",2)]),
            (b"ab",[(b"a",9),(b"ab",8)]),  # never silently sort caller order
            (b"ab",[(b"ab",9),(b"ab",8)]),  # duplicate bytes: first ID wins
            (b"x<marker",[(b"<marker>",1),(b"x",2)]),  # partial tail
            (b"ababa",[(b"bab",1),(b"aba",2),(b"ab",3)]),  # earliest position before table priority
            (b"\xc3\xa9\xe7\x8c\xab!",[(b"\xe7\x8c\xab",2),(b"\xc3\xa9",1)]),
            (b"\xff\x00x",[(b"",0),(b"\x00",3),(b"\xff",4)]),
            (b"<think>[control]<think>",[(b"[control]",20),(b"<think>",21)]),
            (b"xy",[(b"muchlonger",1),(b"",2)]),
        ]
        for text,table in examples:
            with self.subTest(text=text,table=table):self.check(text,table)
        self.assertEqual(model.scan(b"ab",[(b"ab",9),(b"ab",8)],filtered=True)["segments"],[(1,0,2,0)])
        self.assertEqual(model.scan(b"ab",[(b"a",9),(b"ab",8)],filtered=True)["segments"],
                         [(1,0,1,0),(0,1,2,-1)])

    def test_exhaustive_small_alphabet_and_seeded_tables(self):
        # Includes ignored empties,overlaps and duplicate content with different IDs.
        tables=[
            [(b"ab",1),(b"aa",2),(b"a",3),(b"b",4)],
            [(b"",0),(b"b",5),(b"ab",6),(b"b",7)],
            [(b"aba",1),(b"ab",2)],
        ]
        for n in range(7):
            for letters in itertools.product(b"ab",repeat=n):
                text=bytes(letters)
                for table in tables:self.check(text,table)
        rng=random.Random(20261128)
        for _ in range(128):
            table=[(bytes(rng.choice(b"ab<[")for _ in range(rng.randrange(5))),k)for k in range(8)]
            text=bytes(rng.choice(b"ab<[")for _ in range(rng.randrange(32)))
            self.check(text,table)

    def test_necessary_predicate_is_not_full_byte_equality(self):
        table=[(b"<correct>",1),(b"<wrong>",2)]
        self.check(b"<wrong><cor",table)
        self.assertEqual(model.scan(b"<wrong><cor",table,filtered=True)["segments"],
                         [(1,0,7,1),(0,7,11,-1)])

    def test_native_record_rejection_and_complete_capacity_coverage(self):
        prep=dict(cases=[dict(id="x",ids=[8,9],capacity_checks=[0,1,2])])
        cases=dict(x=dict(reference=dict(comparisons=3,segments=[(1,0,2,0)])))
        rows=[dict(kind="trace",ordinal=0,comparisons=3,hits=[[0,2,0]])]
        rows += [dict(kind="ids",ordinal=0,capacity=c,ids=[8,9][:c],
                      projection_equal=True,guards_ok=True)for c in (0,1,2)]
        model.validate_native(rows,cases,prep)
        for kind in ("drop","duplicate","wrong_hits","wrong_calls","wrong_ids","guard","projection","capacity","ordinal"):
            bad=copy.deepcopy(rows)
            if kind=="drop":bad.pop()
            elif kind=="duplicate":bad.append(copy.deepcopy(rows[0]))
            elif kind=="wrong_hits":bad[0]["hits"]=[[0,1,0]]
            elif kind=="wrong_calls":bad[0]["comparisons"]=4
            elif kind=="wrong_ids":bad[-1]["ids"]=[9,8]
            elif kind=="guard":bad[-1]["guards_ok"]=False
            elif kind=="projection":bad[-1]["projection_equal"]=False
            elif kind=="capacity":bad[-1]["capacity"]=3
            else:bad[-1]["ordinal"]=1
            with self.subTest(kind=kind),self.assertRaises(ValueError):model.validate_native(bad,cases,prep)

    def test_retained_actual_native_order_traces_and_all_frozen_IDs(self):
        root=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-tokenizer-match-model-v1")
        if not(root/"model.private.json").exists():self.skipTest("new model receipt not yet collected")
        r=json.loads((root/"model.private.json").read_text(encoding="utf-8"));self.assertTrue(r["passed"])
        model.frozen.files_ok(r["bindings"])
        self.assertEqual(model.baseline.digest(root/"match-model.exe"),r["bridge_sha256"])
        identity=json.loads(Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-cpu-tokenizer-qpc-worker-v2\release-identity\identity.private.json").read_text())
        prep=model.frozen.verify(identity)
        rows=[json.loads(line)for line in (root/"bridge.stdout.private").read_text().splitlines()]
        model.validate_native(rows,r["cases"],prep)
        # Serialized plans are precisely the filtered model partitions.
        for name,c in r["cases"].items():
            self.assertEqual((root/(name+".plan")).read_bytes(),model.encode_plan(c["filtered"]["segments"]))
