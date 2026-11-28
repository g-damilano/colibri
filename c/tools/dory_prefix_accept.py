#!/usr/bin/env python3
"""Measure repeated-request TTFT through the real Colibri engine protocol.

Counter-free; same executable/backend, alternating fresh-process mode groups.
No permanent server or installed configuration change. Private stderr proves
actual hits, rather than inferring hits from latency alone.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import openai_server as gateway

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True,help="Existing linked metadata snapshot directory")
    p.add_argument("--scratch",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--loops",type=int,choices=range(1,5),default=4)
    p.add_argument("--cache",choices=("per_loop","last_loop"),default="per_loop")
    p.add_argument("--groups",type=int,default=3)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--prefill-cancel",action="store_true",
                   help="Also cancel a long extension before DATA and recover its committed prefix")
    args=p.parse_args()
    if args.groups<1 or args.repeats<1:p.error("groups/repeats must be positive")
    args.scratch.mkdir(parents=True,exist_ok=False)
    gateway.ARCH="dory"
    prompt=gateway.render_chat_dory([{"role":"user","content":"Say hello."}])
    different=gateway.render_chat_dory([{"role":"user","content":"The capital of France is"}])
    result={"passed":False,"groups":[],"loops":args.loops,"cache":args.cache}
    expected=None
    for group in range(args.groups):
        for enabled in ((0,1) if group%2==0 else (1,0)):
            log=args.scratch/f"group{group}-prefix{enabled}.stderr"
            env=dict(os.environ,CTX="2048",DORY_LOOPS=str(args.loops),DORY_KV_CACHE=args.cache,
                     GQ_EXACT="1",COLI_CUDA="1",DORY_CUDA_RESIDENT="1",DORY_PREFILL_BATCH="8",
                     DORY_PREFIX_REUSE=str(enabled),DORY_CUDA_TIMING="0")
            env.pop("DORY_ACTIVITY_DLL",None);env.pop("DORY_ACTIVITY_OUT",None)
            samples=[]
            def measure(text,limit=4,cancel=False,before_data=False):
                chunks=[];arrivals=[];first=None;start=time.perf_counter()
                accepted=False
                def accept(info):
                    nonlocal accepted
                    accepted=True
                def data(piece):
                    nonlocal first
                    now=time.perf_counter()
                    if first is None:first=now
                    arrivals.append(now)
                    chunks.append(piece)
                cancelled=False
                try:
                    stats=engine.generate(text,limit,0.,1.,data,
                        cancelled=lambda:cancel and (accepted if before_data else bool(chunks)),
                        on_accept=accept)
                except gateway.ClientCancelled:
                    cancelled=True;stats={"cancelled":True}
                elapsed=time.perf_counter()-start
                if cancel and not cancelled:raise AssertionError("cancellation not observed")
                gaps=[b-a for a,b in zip(arrivals,arrivals[1:])]
                return {"ttft_seconds":None if first is None else first-start,"total_seconds":elapsed,
                         "after_first_data_seconds":None if first is None else start+elapsed-first,
                         "data_interval_seconds":gaps,
                         "accepted":accepted,"text":"".join(chunks),"chunks":len(chunks),"stats":stats}
            original_popen=subprocess.Popen
            def spawn(*a,**kw):
                if a and a[0] and a[0][0]==str(args.engine.resolve()):kw["stderr"]=stderr
                return original_popen(*a,**kw)
            with log.open("wb") as stderr:
                start=time.perf_counter()
                with patch.object(gateway.subprocess,"Popen",spawn):
                    engine=gateway.Engine(args.engine.resolve(),args.model.resolve(),env=env,max_tokens=64)
                ready=time.perf_counter()-start
                try:
                    warmup=measure(prompt)
                    if expected is None:expected=warmup["text"]
                    if warmup["text"]!=expected:raise AssertionError("mode changes generated text")
                    for repeat in range(args.repeats):
                        sample=measure(prompt)
                        if sample["text"]!=expected or sample["ttft_seconds"] is None:
                            raise AssertionError("repeated output/TTFT mismatch")
                        samples.append(sample)
                    # New prompt must miss; returning to previous prompt must
                    # miss once, then hit. Cancellation must preserve recovery.
                    branch=measure(different)
                    replay=measure(prompt)
                    cancellation=measure(prompt,64,True)
                    recovered=measure(prompt)
                    if replay["text"]!=expected or recovered["text"]!=expected:
                        raise AssertionError("branch/cancel replay mismatch")
                    prefill_cancel=prefill_recovered=None
                    if args.prefill_cancel:
                        prefill_cancel=measure(prompt+" word"*512,64,True,True)
                        if prefill_cancel["chunks"]:
                            raise AssertionError("extension cancellation did not precede DATA")
                        prefill_recovered=measure(prompt)
                        if prefill_recovered["text"]!=expected:
                            raise AssertionError("prefill cancellation changed committed-prefix output")
                finally:
                    engine.close()
            diagnostics=[dict(zip(("prompt","reused","snapshot_bytes","device_bytes"),map(int,m)))
                for m in re.findall(r"\[Dory prefix\] prompt=(\d+) reused=(\d+) snapshot_bytes=(\d+) device_bytes=(\d+)",
                                    log.read_text(encoding="utf-8",errors="replace"))]
            if enabled:
                if len(diagnostics)!=args.repeats+5+2*args.prefill_cancel:
                    raise AssertionError("missing prefix diagnostics")
                if diagnostics[0]["reused"]!=0 or not all(r["reused"]==r["prompt"] for r in diagnostics[1:args.repeats+1]):
                    raise AssertionError("repeated requests did not hit")
                if diagnostics[args.repeats+1]["reused"]!=0 or diagnostics[args.repeats+2]["reused"]!=0:
                    raise AssertionError("unrelated branch reused stale state")
                if any(r["reused"]!=r["prompt"] for r in diagnostics[args.repeats+3:args.repeats+5]):
                    raise AssertionError("cancellation/recovery lost committed prefix")
                if args.prefill_cancel:
                    old=diagnostics[0]["prompt"]
                    if diagnostics[-2]["prompt"]<=old or diagnostics[-2]["reused"]!=old:
                        raise AssertionError("cancelled request was not a checkpoint extension")
                    if diagnostics[-1]["prompt"]!=old or diagnostics[-1]["reused"]!=old:
                        raise AssertionError("prefill cancellation discarded committed prefix")
            result["groups"].append({"group":group,"enabled":bool(enabled),"ready_seconds":ready,
                "warmup":warmup,"repeated":samples,"different_prompt":branch,"replay":replay,
                 "cancel":cancellation,"recovered":recovered,"prefix_diagnostics":diagnostics,
                 "prefill_cancel":prefill_cancel,"prefill_recovered":prefill_recovered,
                "private_stderr_sha256":digest(log)})
            args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    summary={}
    for enabled in (False,True):
        samples=[s for g in result["groups"] if g["enabled"]==enabled for s in g["repeated"]]
        gaps=[gap for s in samples for gap in s["data_interval_seconds"]]
        summary["enabled" if enabled else "disabled"]={
            "requests":len(samples),"median_ttft_ms":1000*statistics.median(s["ttft_seconds"] for s in samples),
            "median_total_ms":1000*statistics.median(s["total_seconds"] for s in samples),
            "median_after_first_data_ms":1000*statistics.median(s["after_first_data_seconds"] for s in samples),
            "median_data_interval_ms":1000*statistics.median(gaps) if gaps else None}
    result.update(passed=True,summary=summary,engine_sha256=digest(args.engine),
        backend_sha256=digest(args.engine.parent/"coli_cuda.dll"),
        interpretation="Real protocol first DATA callback and DATA-chunk intervals, not HTTP/network TTFT or a tokenizer-level ITL measurement. Prefix restored asynchronously; subsequent decode/total timings include queued restore work. Feature-off/on fresh-process groups alternate; only identical complete saved prefixes or extensions can hit. Not a general agent benchmark or hardware-counter metric.")
    args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary),flush=True)

if __name__=="__main__":
    main()
