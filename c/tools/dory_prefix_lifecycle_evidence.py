"""Read-only retained serving evidence map.No server,clock collection or backend."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from tools import dory_tokenizer_baseline as baseline

ROOT=baseline.ROOT
REPORTS=("prefix-protocol-per-loop.json","prefix-protocol-last-loop.json",
         "prefix-prefill-cancel-per_loop.json","prefix-prefill-cancel-last_loop.json")
EXTRA=("prefix-serve-per_loop.json","prefix-serve-last_loop.json",
       "prefix-api-per_loop.json","prefix-api-last_loop.json",
       "prefix-api-per_loop.log","prefix-api-last_loop.log")
SOURCES=("c/tools/dory_prefix_lifecycle_evidence.py","c/tools/dory_prefix_accept.py",
         "c/dory_serve.h","c/dory_prefix.h","c/dory.h","c/cuda_chain.cu")
DIAG=re.compile(r"\[Dory prefix\] prompt=(\d+) reused=(\d+) snapshot_bytes=(\d+) device_bytes=(\d+)")
require=baseline.require


def read_bound(path,files):
    path=Path(path).resolve();require(path.stat().st_size<=2*1024*1024,"bounded retained file")
    data=path.read_bytes();require(len(data)<=2*1024*1024,"bounded retained read")
    files[str(path)]=hashlib.sha256(data).hexdigest();return data


def parse_log(text):
    rows=[]
    for match in DIAG.finditer(text):
        row=dict(zip(("prompt","reused","snapshot_bytes","device_bytes"),map(int,match.groups())))
        require(row["prompt"]>0 and 0<=row["reused"]<=row["prompt"] and
                row["device_bytes"]>=row["snapshot_bytes"],"valid diagnostic fields")
        row["line"]=text.count("\n",0,match.start())+1;rows.append(row)
        require(len(rows)<=1024,"bounded diagnostics")
    return rows


def cases(group):
    result=[("warmup",group["warmup"])]
    result +=[(f"repeated/{i}",c)for i,c in enumerate(group["repeated"])]
    result +=[(k,group[k])for k in("different_prompt","replay","cancel","recovered")]
    if group.get("prefill_cancel")is not None:
        result +=[(k,group[k])for k in("prefill_cancel","prefill_recovered")]
    require(len(result)<=32,"bounded group cases");return result


def classify(diag,label=None,case=None):
    """Only native reuse and explicit outcomes;never cache_hit_percent/time/RSS."""
    if diag["reused"]>0:return "PROTECTED_REUSE_AT_PREPARE"
    if case is None:return "UNJOINED_MISS_STATE_UNKNOWN"
    stats=case.get("stats",{})
    if stats.get("cancelled")is True:
        if label=="prefill_cancel"and case.get("accepted")is True and case.get("chunks")==0:
            return "POTENTIAL_INVALID_CANCEL_WINDOW_UNMEASURED"
        if type(case.get("chunks"))is int and case["chunks"]>0:
            return "MISS_WITH_DATA_RESAVE_PATH"
        return "CANCEL_STATE_UNKNOWN"
    if type(stats.get("completion_tokens"))is int and stats["completion_tokens"]>=0:
        return "COMPLETED_MISS_RESAVE_PATH"
    return "OUTCOME_UNKNOWN"


def source_basis(files):
    for name in SOURCES:read_bound(ROOT/name,files)
    serve=(ROOT/"c/dory_serve.h").read_text(encoding="utf-8")
    prepare=serve.index("if(prefix_reuse)reused=dory_prefix_prepare")
    prefill=serve.index("dory_prefill_logits(&state")
    save=serve.index("dory_prefix_save(&state")
    diag=serve.index('[Dory prefix] prompt=')
    decode=serve.index("double decode_start")
    fail=serve.index("if (failed) {dory_prefix_invalidate")
    require(prepare<prefill<save<diag<decode<fail,"current source diagnostic event order")
    require("if(prefix_reuse && !stopped && !failed && reused!=n &&"in serve,
            "save conditional/cancellation scope")


def analyze(public,private):
    public,private=Path(public),Path(private);files={};source_basis(files)
    observations=[];groups=[];unlocated=[]
    for name in REPORTS:
        report=json.loads(read_bound(public/name,files))
        require(report["passed"]is True and len(report["groups"])<=16,"bounded qualified historical report")
        for g in report["groups"]:
            require(type(g["enabled"])is bool,"explicit feature block")
            stderr=private/("dory-"+name.removesuffix(".json")+"-v1")/f"group{g['group']}-prefix{int(g['enabled'])}.stderr"
            raw_status="missing"
            if stderr.exists():
                text=read_bound(stderr,files).decode("utf-8")
                require(files[str(stderr.resolve())]==g["private_stderr_sha256"],"historical stderr identity")
                raw=[{k:v for k,v in d.items()if k!="line"}for d in parse_log(text)]
                require(raw==g["prefix_diagnostics"],"full native diagnostic replay");raw_status="hash_matched"
            else:unlocated.append(str(stderr))
            require(g["enabled"]or not g["prefix_diagnostics"],"disabled block not reuse evidence")
            groups.append(dict(report=name,group=g["group"],enabled=g["enabled"],raw_status=raw_status))
            if not g["enabled"]:continue
            sequence=cases(g)
            require(len(sequence)==len(g["prefix_diagnostics"]),"case/diagnostic sequence coverage")
            for i,((label,case),d)in enumerate(zip(sequence,g["prefix_diagnostics"])):
                require(all(type(v)is int and v>=0 for v in d.values()) and
                        0<=d["reused"]<=d["prompt"],"integer diagnostic record")
                if "prompt_tokens"in case.get("stats",{}):
                    require(case["stats"]["prompt_tokens"]==d["prompt"],"case/native prompt association")
                observations.append(dict(report=name,group=g["group"],ordinal=i,case=label,
                    classification=classify(d,label,case),diagnostic=d,
                    engine_sha256=report.get("engine_sha256"),raw_status=raw_status,
                    invalid_interval_seconds=None,stream_completion_proven=False,
                    interpretation_scope="current-source-consistent event mapping,not historical binary/source equivalence"))
    for cache in("per_loop","last_loop"):
        report=json.loads(read_bound(public/f"prefix-api-{cache}.json",files))
        require(report["passed"]is True and report["cache"]==cache,"API report/cache")
        text=read_bound(public/f"prefix-api-{cache}.log",files).decode("utf-8")
        context=re.search(r"\[Dory\] loops=(\d+) cache=(\w+) ctx=(\d+)",text)
        require(context is not None and context[2]==cache and
                int(context[3])==report["health"]["context_tokens"],"API log/report context")
        for i,d in enumerate(parse_log(text)):
            observations.append(dict(report=f"prefix-api-{cache}.log",ordinal=i,
                line=d.pop("line"),classification=classify(d),diagnostic=d,
                context=int(context[3]),engine_sha256=report.get("engine_sha256"),
                invalid_interval_seconds=None,stream_completion_proven=False,
                interpretation_scope="unjoined API diagnostic:no request IDs/valid bits/timestamps"))
        # These separate serving reports lack per-request ownership diagnostics.
        serve=json.loads(read_bound(public/f"prefix-serve-{cache}.json",files))
        require(serve["passed"]is True,"historical serving report")
    counts=Counter(o["classification"]for o in observations)
    return dict(passed=True,scope="bounded read-only retained synthetic serving qualification evidence",
        files=files,groups=groups,observations=observations,classification_counts=dict(counts),
        missing_private_logs=unlocated,diagnostic_records=len(observations),
        serving_reports_without_ownership_trace=2,
        persistent_invalid_windows_demonstrated=0,
        invalid_window_duration_established=False,real_traffic_eligibility_established=False,
        checked_retirement_proven=False,decision="ELIGIBILITY_UNESTABLISHED_DEFER_BACKEND_IMPLEMENTATION",
        candidate_implemented=False,GPU_runs=0,timing_runs=0,performance_qualified=False)


def record(public,private,directory):
    directory=Path(directory).resolve()
    require(not directory.exists(),"new CPU evidence directory")
    r=analyze(public,private);directory.mkdir(exist_ok=False)
    (directory/"mapping.private.json").write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    require(all(baseline.digest(f)==h for f,h in r["files"].items()),"unchanged retained evidence/source")
    return r
