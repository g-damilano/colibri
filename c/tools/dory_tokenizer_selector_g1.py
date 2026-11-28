"""Isolated untimed native G1 selector correctness;no timing/default mutation."""
import json
from pathlib import Path
import random
import struct
import sys

from tools import dory_tokenizer_baseline as baseline
from tools import dory_tokenizer_qpc as frozen
from tools import dory_tokenizer_match_model as model

ROOT=baseline.ROOT
CONTRACT="docs/experiments/dory-native/tokenizer-selector-g1-contract.json"
SOURCES=("c/tests/dory_added_selector.h","c/tests/dory_tokenizer_selector_g1.c",
         "c/tools/dory_tokenizer_selector_g1.py",CONTRACT)
require=baseline.require


def fixtures():
    explicit=[
        (b"",[(b"",0),(b"a",1)]),
        (b"plain",[]),
        (b"x<abc><ab><a>tail",[(b"<abc>",4),(b"<ab>",3),(b"<a>",2)]),
        (b"aaa",[(b"aa",1),(b"a",2)]),
        (b"ab",[(b"a",9),(b"ab",8)]),
        (b"ab",[(b"ab",9),(b"ab",8)]),
        (b"x<marker",[(b"<marker>",1),(b"x",2)]),
        (b"ababa",[(b"bab",1),(b"aba",2),(b"ab",3)]),
        (b"\xc3\xa9\xe7\x8c\xab!",[(b"\xe7\x8c\xab",2),(b"\xc3\xa9",1)]),
        (b"\xff\x00x",[(b"",0),(b"\x00",3),(b"\xff",4)]),
        (b"<think>[control]<think>",[(b"[control]",20),(b"<think>",21)]),
        (b"<wrong><cor",[(b"<correct>",1),(b"<wrong>",2)]),
    ]
    rows=[dict(id=f"adverse-{i}",text=text,table=table,custom=True)for i,(text,table)in enumerate(explicit)]
    rng=random.Random(20261128)
    for i in range(64):
        table=[(bytes(rng.choice(b"ab<[")for _ in range(rng.randrange(5))),k)for k in range(8)]
        text=bytes(rng.choice(b"ab<[")for _ in range(rng.randrange(32)))
        rows.append(dict(id=f"seeded-{i}",text=text,table=table,custom=True))
    return rows


def oracle(text,table):
    """Independent per-entry bytes.find,earliest position then original index."""
    result=[];cursor=0
    while cursor<len(text):
        matches=[(pos,k,len(s))for k,(s,_)in enumerate(table)if s
                 for pos in [text.find(s,cursor)]if pos>=0]
        if not matches:
            result.append((0,cursor,len(text),-1));break
        pos,k,n=min(matches)
        if pos>cursor:result.append((0,cursor,pos,-1))
        result.append((1,pos,pos+n,k));cursor=pos+n
    return result


def suite_bytes(cases):
    output=bytearray(b"DGS1"+struct.pack("<I",len(cases)))
    for c in cases:
        custom=c["custom"];table=c["table"]if custom else []
        output+=struct.pack("<III",int(custom),len(c["text"]),len(table))+c["text"]
        for s,i in table:output+=struct.pack("<II",len(s),i)+s
    return output


def validate(rows,cases):
    require(rows and rows[-1]==dict(kind="end",passed=True,live_indices=0),"native G1 footer/cleanup")
    results=[];at=0
    for ordinal,case in enumerate(cases):
        trace=rows[at];at+=1
        expected=[list(s[1:])for s in case["segments"]if s[0]]
        require(trace["kind"]=="trace" and trace["ordinal"]==ordinal and
                trace["reference_hits"]==trace["selector_hits"]==expected and
                trace["index_bytes"]==(257+len(case["table"]))*4,"native exact hit/span/index identity")
        ids=[];capacities=set();full=None
        while at<len(rows)-1 and rows[at]["kind"]=="ids":
            row=rows[at];at+=1;cap=row["capacity"]
            require(type(cap) is int and cap>=0 and cap not in capacities and row["ordinal"]==ordinal and
                    row["exact"] is True and row["guards_ok"] is True and row["index_unchanged"] is True,
                    "native full-ID/guard/index/capacity")
            baseline.ids_sha(row["ids"])
            if full is None:
                require(cap==len(case["text"])+64,"native full-capacity first")
                full=row["ids"]
                if not case["custom"]:require(full==case["frozen_ids"],"complete independent frozen IDs")
            require(row["ids"]==full[:cap],"complete reference/selector capacity prefix")
            capacities.add(cap);ids.append(row)
        require(full is not None and capacities=={0,max(0,len(full)-1),len(full),len(case["text"])+64},
                "native complete capacity coverage")
        results.append(dict(id=case["id"],hit_count=len(expected),tokens=len(full),
                            index_bytes=trace["index_bytes"],capacity_pairs=len(capacities),
                            full_ids_u32le_sha256=baseline.ids_sha(full)))
    require(at==len(rows)-1,"native no missing/extra records")
    return results


def run(compiler,identity_path,model_path,directory,*,authorized=False):
    require(authorized is True,"explicit isolated native G1 authorization")
    require(sys.platform=="win32","qualified Windows CPU scope")
    identity_path,model_path,compiler=map(lambda p:Path(p).resolve(),(identity_path,model_path,compiler))
    require(baseline.digest(identity_path)=="4cd04c8ccdfdce3dd8e4e885daf7eba54fac14b63b7840c1aa085103579d8174",
            "frozen48file identity")
    identity=json.loads(identity_path.read_text(encoding="utf-8"));prep=frozen.verify(identity)
    require(baseline.digest(model_path)=="8b4bd72109448748f64a649dd1aeec8c6c460f70a76d2b4d07e910d517c57058",
            "qualified G0 receipt")
    old=json.loads(model_path.read_text(encoding="utf-8"));require(old["passed"],"G0 prerequisite")
    frozen.files_ok(old["bindings"]);frozen.files_ok(old["files"])
    require(str(compiler)in identity["files"],"qualified compiler")
    contract=json.loads((ROOT/CONTRACT).read_text(encoding="utf-8"))
    require(contract["candidate_timing_allowed"] is False and contract["timing_runs"]==0,"G1 correctness-only contract")
    bindings=dict(identity["files"])
    bindings.update({str((ROOT/p).resolve()):baseline.digest(ROOT/p)for p in SOURCES})
    bindings[str(model_path)]=baseline.digest(model_path)
    table_log=model_path.parent/"table.stdout.private"
    bindings[str(table_log)]=baseline.digest(table_log)
    table=[(bytes.fromhex(r["hex"]),r["id"])for r in
           [json.loads(line)for line in table_log.read_text().splitlines()]]
    retained=Path(identity["preparation"]).parent
    cases=[dict(id=c["id"],text=(retained/(c["id"]+".utf8")).read_bytes(),table=table,
                custom=False,frozen_ids=c["ids"])for c in prep["cases"]]+fixtures()
    for c in cases:
        c["segments"]=oracle(c["text"],c["table"])
        require(c["segments"]==model.scan(c["text"],c["table"],filtered=True)["segments"],
                "independent ordered span oracle")
    directory=Path(directory).resolve();directory.mkdir(exist_ok=False)
    receipt=dict(passed=False,contract_sha256=baseline.digest(ROOT/CONTRACT),
                 native_candidate_implemented=True,isolated_only=True,production_mutations=0,
                 candidate_timing_allowed=False,timing_runs=0,GPU_runs=0,performance_qualified=False)
    try:
        env,_=baseline.clean_environment(compiler);binary=directory/"selector-g1.exe"
        command=[str(compiler),*baseline.FLAGS,str((ROOT/SOURCES[1]).resolve()),"-o",str(binary),"-lm"]
        baseline.run_leaf(command,env,60,directory,"build")
        test=baseline.run_leaf([str(binary),"--self-test"],env,10,directory,"self-test")
        require(json.loads(test)==dict(kind="self_test",passed=True,live_indices=0),"native failure/ownership self-test")
        suite=directory/"suite.private.bin";suite.write_bytes(suite_bytes(cases))
        tokenizer=next(p for p,h in identity["files"].items()if h==baseline.TOKENIZER_SHA)
        output=baseline.run_leaf([str(binary),"--suite",tokenizer,str(suite)],env,30,directory,"suite")
        rows=[json.loads(line)for line in output.decode().splitlines()]
        results=validate(rows,cases);frozen.files_ok(bindings)
        receipt.update(passed=True,bindings=bindings,build_command=command,native_rows=rows,results=results,
                       executable_sha256=baseline.digest(binary),capacity_pairs=sum(r["capacity_pairs"]for r in results),
                       native_suite_starts=1,native_self_test_starts=1)
        return receipt
    except BaseException as error:
        receipt["failure"]=f"{type(error).__name__}: {error}";raise
    finally:
        receipt["files"]={str(p):baseline.digest(p)for p in directory.iterdir()if p.is_file()}
        (directory/"g1.private.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
