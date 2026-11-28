"""Untimed frozen-input allocator/ownership observation.No candidate or timer."""
import json
from pathlib import Path
import sys

from tools import dory_tokenizer_baseline as baseline
from tools import dory_tokenizer_qpc as reference

ROOT=baseline.ROOT
SOURCES=("c/tests/dory_tokenizer_attribution.c","c/tools/dory_tokenizer_attribution.py")
require=baseline.require


def validate(rows,order,preparation):
    require(len(rows)==len(order)+1 and rows[0]["kind"]=="profile","attribution framing")
    p=rows[0]
    require(p==dict(kind="profile",nsp=1000,rankbpe=0,ndig1=1,gpt2=0,deepseek=0,
                    kimi=0,o200k=1,tekken=2,nfc=0),"actual Dory dispatch profile")
    cases={c["id"]:c for c in preparation["cases"]}
    result={}
    for i,(name,row) in enumerate(zip(order,rows[1:])):
        case=cases[name]
        require(row["kind"]=="encode" and row["ordinal"]==i and
                row["input_bytes"]==case["utf8_bytes"] and row["ids"]==case["ids"] and
                baseline.ids_sha(row["ids"])==case["ids_u32le_sha256"],"complete frozen IDs")
        require(row["guards_ok"] is True and row["tok_struct_unchanged"] is True and
                row["final_live_requested_bytes"]==0 and row["allocations"]==row["frees"],
                "caller guards/encode ownership")
        sites=row["sites"]
        require(len({(s["function"],s["line"])for s in sites})==len(sites),"unique allocation sites")
        for s in sites:
            require(all(type(s[k]) is int and s[k]>=0 for k in s if k!="function"),"nonnegative site counts")
            require(s["allocations"]==s["frees"] and s["largest_request"]<=s["requested_bytes"] and
                    s["peak_live_requested_bytes"]<=row["peak_live_requested_bytes"],"site ownership")
            require(s["function"] in {"tok_encode","pretok_chunk_o200k","bpe_piece","hm_get"},
                    "scope matched source dispatch")
        require(sum(s["allocations"]for s in sites)==row["allocations"],"allocation accounting")
        value=dict(row);value.pop("ordinal");result[name]=value
    return result


def run(compiler,identity_path,directory,*,authorized=False):
    require(authorized is True,"explicit untimed attribution authorization")
    require(sys.platform=="win32","Windows qualified CPU observer")
    identity_path=Path(identity_path).resolve()
    require(baseline.digest(identity_path)=="4cd04c8ccdfdce3dd8e4e885daf7eba54fac14b63b7840c1aa085103579d8174",
            "frozen48file identity")
    identity=json.loads(identity_path.read_text(encoding="utf-8"))
    prep=reference.verify(identity)
    require(baseline.digest(compiler)==next(h for f,h in prep["files"].items()if f==str(Path(compiler).resolve())),
            "qualified compiler")
    directory=Path(directory).resolve();directory.mkdir(exist_ok=False)
    receipt=dict(passed=False,scope="untimed allocator and comparison-request observation only",
                 native_observer_starts=0,GPU_runs=0,candidate_implemented=False,timing_runs=0)
    before=dict(identity["files"])
    before.update({str((ROOT/s).resolve()):baseline.digest(ROOT/s) for s in SOURCES})
    try:
        env,_=baseline.clean_environment(compiler)
        binary=directory/"attribution.exe"
        command=[str(compiler),*baseline.FLAGS,str((ROOT/SOURCES[0]).resolve()),"-o",str(binary),"-lm"]
        baseline.run_leaf(command,env,60,directory,"build")
        baseline.run_leaf([str(binary),"--ownership-self-test"],env,10,directory,"self-test")
        order=[c["id"]for c in prep["cases"]]
        tokenizer=next(f for f,h in prep["files"].items()if h==baseline.TOKENIZER_SHA)
        retained=Path(identity["preparation"]).parent
        observed=[]
        for tag,names in (("forward",order),("reverse",list(reversed(order)))):
            args=[str(binary),tokenizer,*[str(retained/(n+".utf8"))for n in names]]
            receipt["native_observer_starts"]+=1
            data=baseline.run_leaf(args,env,15,directory,tag)
            rows=[json.loads(line)for line in data.decode("utf-8").splitlines()]
            observed.append(validate(rows,names,prep))
        require(observed[0]==observed[1],"order-independent complete IDs/allocation trace")
        reference.files_ok(before)
        receipt.update(passed=True,cases=observed[0],build_command=command,inputs=before,
                       observer_sha256=baseline.digest(binary),self_test_starts=1,
                       instrumented_encodes=12)
        return receipt
    except BaseException as error:
        receipt["failure"]=f"{type(error).__name__}: {error}";raise
    finally:
        receipt["files"]={str(p):baseline.digest(p)for p in directory.iterdir()if p.is_file()}
        (directory/"attribution.private.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
