"""Untimed G0 ordered first-byte matching model;no engine implementation/timer."""
import json
from pathlib import Path
import struct
import sys

from tools import dory_tokenizer_baseline as baseline
from tools import dory_tokenizer_qpc as frozen

require=baseline.require
ROOT=baseline.ROOT
SOURCES=("c/tests/dory_tokenizer_match_model.c","c/tools/dory_tokenizer_match_model.py")


def scan(text,table,*,filtered=False):
    """table is authoritative ordered (raw content bytes,ID);never re-sort."""
    require(type(text) is bytes and all(type(s) is bytes and type(i) is int for s,i in table),
            "raw byte matching contract")
    buckets={}
    if filtered:
        for k,(s,_) in enumerate(table):
            if s:buckets.setdefault(s[0],[]).append(k)
    segments=[];comparisons=visits=0;i=0
    while i<len(text):
        hit=None
        for j in range(i,len(text)):
            for k in (buckets.get(text[j],()) if filtered else range(len(table))):
                visits+=1;s,_=table[k]
                if s and j+len(s)<=len(text):
                    comparisons+=1
                    if text.startswith(s,j):
                        hit=(j,j+len(s),k);break
            if hit is not None:break
        end=len(text) if hit is None else hit[0]
        if end>i:segments.append((0,i,end,-1))
        if hit is None:break
        segments.append((1,*hit));i=hit[1]
    return dict(segments=segments,comparisons=comparisons,candidate_visits=visits)


def encode_plan(segments):
    return b"DFB1"+struct.pack("<I",len(segments))+b"".join(struct.pack("<iiii",*s)for s in segments)


def validate_native(rows,cases,prep):
    seen=set();traces=set()
    for row in rows:
        require(type(row["ordinal"]) is int and 0<=row["ordinal"]<len(prep["cases"]),"native case ordinal")
        case=prep["cases"][row["ordinal"]];name=case["id"]
        if row["kind"]=="trace":
            ref=cases[name]["reference"]
            require(name not in traces and row["comparisons"]==ref["comparisons"] and row["hits"]==
                    [list(s[1:])for s in ref["segments"]if s[0]],"actual native hit/order/call-count trace")
            traces.add(name)
        else:
            cap=row["capacity"]
            require(type(cap) is int and cap in case["capacity_checks"] and (name,cap) not in seen,
                    "native capacity coverage")
            require(row["kind"]=="ids" and row["projection_equal"] is True and row["guards_ok"] is True and
                    row["ids"]==case["ids"][:cap],"complete native/projected/frozen IDs")
            seen.add((name,cap))
    require(traces==set(cases) and seen=={(c["id"],cap)for c in prep["cases"]for cap in c["capacity_checks"]},
            "complete native coverage")


def run(compiler,identity_path,directory,*,authorized=False):
    require(authorized is True,"explicit untimed matching model authorization")
    require(sys.platform=="win32","qualified Windows native bridge")
    identity_path=Path(identity_path).resolve()
    require(baseline.digest(identity_path)=="4cd04c8ccdfdce3dd8e4e885daf7eba54fac14b63b7840c1aa085103579d8174",
            "frozen release identity")
    identity=json.loads(identity_path.read_text(encoding="utf-8"));prep=frozen.verify(identity)
    compiler=Path(compiler).resolve()
    require(str(compiler) in identity["files"],"qualified compiler")
    directory=Path(directory).resolve();directory.mkdir(exist_ok=False)
    bindings=dict(identity["files"])
    bindings.update({str((ROOT/s).resolve()):baseline.digest(ROOT/s)for s in SOURCES})
    receipt=dict(passed=False,scope="untimed G0 ordered first-byte model and actual reference span/ID bridge",
                 timing_runs=0,GPU_runs=0,native_candidate_implemented=False,candidate_timing_allowed=False)
    try:
        env,_=baseline.clean_environment(compiler);binary=directory/"match-model.exe"
        command=[str(compiler),*baseline.FLAGS,str((ROOT/SOURCES[0]).resolve()),"-o",str(binary),"-lm"]
        baseline.run_leaf(command,env,60,directory,"build")
        tokenizer=next(f for f,h in prep["files"].items()if h==baseline.TOKENIZER_SHA)
        exported=baseline.run_leaf([str(binary),"--export",tokenizer],env,15,directory,"table")
        rows=[json.loads(line)for line in exported.decode().splitlines()]
        require(len(rows)==1000 and all(r["index"]==i for i,r in enumerate(rows)),"actual native order")
        table=[(bytes.fromhex(r["hex"]),r["id"])for r in rows]
        require(all(len(table[i][0])>=len(table[i+1][0])for i in range(len(table)-1)),"native longest-first")
        asset=json.loads(Path(tokenizer).read_text(encoding="utf-8"))
        require(sorted(table)==sorted((t["content"].encode(),t["id"])for t in asset["added_tokens"]),
                "complete tokenizer/native added table")
        cases={};args=[str(binary),"--verify",tokenizer]
        retained=Path(identity["preparation"]).parent
        for case in prep["cases"]:
            name=case["id"];text=(retained/(name+".utf8")).read_bytes()
            reference=scan(text,table);filtered=scan(text,table,filtered=True)
            require(reference["segments"]==filtered["segments"],"exact ordered span model")
            plan=directory/(name+".plan");plan.write_bytes(encode_plan(filtered["segments"]))
            args.extend([str(retained/(name+".utf8")),str(plan)])
            cases[name]=dict(reference=reference,filtered=filtered)
        output=baseline.run_leaf(args,env,30,directory,"bridge")
        native=[json.loads(line)for line in output.decode().splitlines()]
        validate_native(native,cases,prep)
        frozen.files_ok(bindings)
        receipt.update(passed=True,cases=cases,native_rows=native,bindings=bindings,
                       build_command=command,bridge_sha256=baseline.digest(binary),
                       native_process_starts=2,native_reference_encodes=22,span_replays=22,
                       native_order_entries=1000)
        return receipt
    except BaseException as error:
        receipt["failure"]=f"{type(error).__name__}: {error}";raise
    finally:
        receipt["files"]={str(p):baseline.digest(p)for p in directory.iterdir()if p.is_file()}
        (directory/"model.private.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
