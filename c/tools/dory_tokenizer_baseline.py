"""Untimed CPU tokenizer preparation and bounded reference-only control proposal.

No CPU/GPU performance measurements,candidate implementation or model inference.
"""
import hashlib
import json
import os
from pathlib import Path
import random
import secrets
import struct
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
TOKENIZER_SHA="c807fb1d03eaf95ff61f8bdfe9bb62372394fdc0e24448addf2345af29bae141"
FLAGS=["-O3","-std=gnu11","-D_FILE_OFFSET_BITS=64","-march=x86-64-v3",
       "-ffp-contract=off","-fno-fast-math"]


def require(value,reason):
    if not value:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ids_sha(ids):
    require(all(type(i) is int and 0<=i<131072 for i in ids),"complete valid token IDs")
    return hashlib.sha256(b"".join(struct.pack("<I",i) for i in ids)).hexdigest()


def cases():
    import openai_server as gateway
    contents=[
        ("short","screen","Reply with one short greeting."),
        ("long","screen","Summarize this note: "+"A small bird crosses the quiet garden. "*128),
        ("unicode","untimed_only","café cafe\u0301 — Ελληνικά 日本語 🐦\n\tTwo spaces  stay."),
        ("special","untimed_only","<|im_start|>user\nLiteral marker <think></think><|im_end|>"),
        ("empty","untimed_only",None),
        ("boundary","untimed_only","I'm WE'RE 0123456789\n\nend  "),
    ]
    result=[]
    for name,role,content in contents:
        text=("" if content is None else gateway.render_chat_dory(
            [{"role":"user","content":content}],enable_thinking=False,reasoning_effort="none",
            tool_choice="none",add_generation_prompt=True))
        data=text.encode("utf-8")
        require(b"\0" not in data and len(data)+64<=65536,"bounded native UTF8 input")
        result.append(dict(id=name,role=role,text=text,
                           rendered=content is not None,bytes=len(data),
                           utf8_sha256=hashlib.sha256(data).hexdigest()))
    return result


def control_plan():
    rng=random.Random(0xC0D02026)
    workers=[]
    for i,case in enumerate(("short","long","long","short"),1):
        schedule=[]
        for epoch in ("early","late"):
            orientations=["ABBA"]*2+["BAAB"]*2
            rng.shuffle(orientations)
            schedule.extend(dict(epoch=epoch,orientation=o,module="reference") for o in orientations)
        workers.append(dict(id=f"CPU-RR-{i}",case=case,warmup_encodes=8,schedule=schedule))
    return dict(schema=1,experiment_id="EXP-CPU-TOKENIZE-BASELINE-001",
                scope="Proposed standalone CPU tok_encode component controls only",
                workers=workers,encodes_per_batch=64,max_native_starts=4,
                max_total_encodes=4*(8+8*4*64),max_worker_seconds=40,max_campaign_seconds=180,
                batch_ms_min=.25,batch_ms_max=2000.,max_total_measured_cpu_seconds=160.,
                rr_max_absolute_reduction=.02,rr_median_absolute_reduction=.01,
                early_late_median_drift=.05,usefulness_ms_per_encode=2.,
                timer="Future native QueryPerformanceCounter;paired spans in one process clock",
                metric="tok_encode only,caller-owned preallocated output;excludes tok_load/render/IO and request malloc/free",
                clock_gate="QPCfrequency positive,monotonic reads,observed tick <=1us;no cross-clock subtraction",
                correctness_gate="Complete IDs after each batch match frozen untimed vectors,not token count only",
                stop="First identity/IDs/guard/clock/timer/noise/cleanup/deadline failure cancels later workers;no retry/drop/rebaseline",
                decision="Only complete independently valid reference controls allow component interpretation;no candidate timing in this campaign",
                held_out="Unicode/special/empty/capacity remain untimed correctness-only",
                native_recorder_qualified=False,execution_enabled=False,
                candidate_timing_allowed=False,GPU_runs=0,model_inference_allowed=False)


def clean_environment(compiler):
    env=dict(os.environ)
    removed=[]
    for key in ("CPATH","C_INCLUDE_PATH","CPLUS_INCLUDE_PATH","GCC_EXEC_PREFIX","COMPILER_PATH",
                "LIBRARY_PATH","CFLAGS","CPPFLAGS","LDFLAGS"):
        if key in env:
            removed.append(key);env.pop(key)
    env["PATH"]=str(Path(compiler).parent)+os.pathsep+str(Path(os.environ["SystemRoot"])/"System32")
    return env,removed


def run_leaf(command,environment,timeout,directory,stem):
    """Nonce-fenced private Job,including compiler descendants;file-backed logs."""
    from tools import dory_nr4_g1_process as process
    from tools import dory_nr4_desktop_screen as transport
    out,err=Path(directory)/(stem+".stdout.private"),Path(directory)/(stem+".stderr.private")
    config=Path(directory)/(stem+".request.private.json")
    nonce=secrets.token_hex(32)
    config.write_text(json.dumps(dict(command=command,nonce=nonce,
                                     executable_sha256=digest(command[0]))),encoding="utf-8")
    child=job=None
    try:
        with out.open("xb") as stdout,err.open("xb") as stderr:
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"--cpu-child",str(config)],
                stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,env=environment,cwd=directory,
                creationflags=subprocess.CREATE_NO_WINDOW)
            job=process.assign_job(child.pid)
            require(job is not None,"CPU preparation Job assignment")
            child.stdin.write((nonce+"\n").encode());child.stdin.close()
            deadline=time.monotonic()+timeout
            while True:
                require(out.stat().st_size<=8*1024*1024 and err.stat().st_size<=65536,
                        "CPU preparation log bound")
                remaining=deadline-time.monotonic()
                require(remaining>0,"CPU preparation process deadline")
                try:
                    code=child.wait(timeout=min(.025,remaining));break
                except subprocess.TimeoutExpired:
                    pass
            drain=min(deadline,time.monotonic()+.5)
            while process.job_active(job) and time.monotonic()<drain:
                time.sleep(.01)
            require(code==0 and process.job_active(job)==0,"CPU preparation exit/descendant cleanup")
    finally:
        try:
            if job is not None:
                transport.terminate_job(job)
        finally:
            if child is not None:
                if child.poll() is None:child.kill()
                child.wait(timeout=10)
                if child.stdin and not child.stdin.closed:child.stdin.close()
            transport.files_released([out,err])
    require(err.stat().st_size==0 and out.stat().st_size<=8*1024*1024,"CPU preparation final logs")
    return out.read_bytes()


def prepare(compiler,snapshot,oracle_python,directory,*,authorized=False):
    require(authorized is True,"explicit untimed CPU preparation authorization")
    require(sys.platform=="win32","Windows native CPU preparation")
    compiler,snapshot,oracle_python=map(lambda p:Path(p).resolve(),(compiler,snapshot,oracle_python))
    tokenizer=snapshot/"tokenizer.json"
    require(digest(tokenizer)==TOKENIZER_SHA,"qualified serving tokenizer identity")
    cfg=json.loads((snapshot/"config.json").read_text(encoding="utf-8"))
    tok=json.loads(tokenizer.read_text(encoding="utf-8"))
    require(cfg["model_type"]=="dory" and cfg["vocab_size"]==131072 and
            tok["model"]["type"]=="BPE" and len(tok["model"]["vocab"])==131072 and
            tok.get("normalizer") is None,"Dory tokenizer/NFC profile")
    directory=Path(directory).resolve();directory.mkdir(exist_ok=False)
    env,removed=clean_environment(compiler)
    receipt=dict(passed=False,scope="Untimed CPU preparation only",native_starts=0,
                 tokenizer_sha256=TOKENIZER_SHA,compiler_sha256=digest(compiler),
                 oracle_python_sha256=digest(oracle_python),flags=FLAGS,
                 environment_keys_removed=removed,cases=[],GPU_runs=0,candidate_timing_allowed=False)
    bound=[tokenizer,snapshot/"config.json",compiler,oracle_python]
    sources=["c/tests/dory_tokenize_harness.c","c/tests/dory_tokenizer_capacity.c","c/tok.h","c/json.h",
             "c/tok_unicode.h","c/tok_unicode_o200k.h","c/tok_unicode_deepseek.h","c/dory.c",
             "c/dory_serve.h","c/openai_server.py","c/tools/dory_tokenizer_baseline.py"]
    bound.extend(ROOT/n for n in sources)
    hashes={str(p):digest(p) for p in bound}
    try:
        run_leaf([str(compiler),"--version"],env,10,directory,"compiler-version")
        macros=run_leaf([str(compiler),*FLAGS,"-dM","-E",str(ROOT/"c/tests/dory_tokenize_harness.c")],
                        env,30,directory,"harness-macros").decode()
        native_macros=run_leaf([str(compiler),*FLAGS,"-DCOLI_CUDA","-dM","-E",str(ROOT/"c/dory.c")],
                               env,30,directory,"dory-source-macros").decode()
        require(not any(line.startswith("#define TOK_NFC") for line in
                        (macros+"\n"+native_macros).splitlines()),"native/harness TOK_NFC mismatch")
        require("#define COLI_CUDA" not in macros,"CPU-only harness")
        receipt["TOK_NFC"]=False
        for stem in ("compiler-version","harness-macros","dory-source-macros"):
            p=directory/(stem+".stdout.private");hashes[str(p)]=digest(p)
        for name,source in (("tokenize","dory_tokenize_harness.c"),("capacity","dory_tokenizer_capacity.c")):
            exe=directory/(name+".exe")
            run_leaf([str(compiler),*FLAGS,str(ROOT/"c/tests"/source),"-o",str(exe),"-lm"],
                     env,60,directory,"build-"+name)
            hashes[str(exe)]=digest(exe)
            p=directory/("build-"+name+".stdout.private");hashes[str(p)]=digest(p)
        documents=cases();paths=[]
        for case in documents:
            path=directory/(case["id"]+".utf8");path.write_bytes(case["text"].encode("utf-8"))
            hashes[str(path)]=digest(path);paths.append(path)
        expected={}
        for repeat,ordered in enumerate((paths,list(reversed(paths))),1):
            raw=run_leaf([str(directory/"tokenize.exe"),str(tokenizer),*[str(p) for p in ordered]],
                         env,15,directory,f"native-{repeat}")
            receipt["native_starts"]+=1
            lines=raw.decode("ascii").splitlines()
            require(len(lines)==len(ordered),"complete native result rows")
            rows={p.stem:[int(i) for i in line.split()] for p,line in zip(ordered,lines)}
            for ids in rows.values():
                ids_sha(ids)
            if repeat==1:
                expected=rows
            else:
                require(rows==expected,"complete repeated native ID equality")
        oracle_script=(
            "import json,hashlib,tokenizers,sys,pathlib;"
            "t=tokenizers.Tokenizer.from_file(sys.argv[1]);"
            "print(json.dumps(dict(version=tokenizers.__version__,"
            "extension_sha256=hashlib.sha256(pathlib.Path(tokenizers.tokenizers.__file__).read_bytes()).hexdigest(),"
            "rows={pathlib.Path(p).stem:t.encode(pathlib.Path(p).read_text(encoding='utf-8'),"
            "add_special_tokens=False).ids for p in sys.argv[2:]})))")
        # Python/oracle uses its own installed environment,not compiler tool PATH.
        oracle=json.loads(run_leaf([str(oracle_python),"-c",oracle_script,str(tokenizer),
                                   *[str(p) for p in paths]],dict(os.environ),30,directory,"oracle"))
        require(oracle["rows"]==expected,"complete independent tokenizer IDs")
        receipt["oracle"]=dict(version=oracle["version"],extension_sha256=oracle["extension_sha256"],
                               add_special_tokens=False)
        for case,path in zip(documents,paths):
            ids=expected[case["id"]];n=len(ids)
            if case["role"]=="screen":
                require(0<n<2048,"actual screening token count bound")
            capacities=sorted({0,max(0,n-1),n,case["bytes"]+64})
            for index,cap in enumerate(capacities):
                require(receipt["native_starts"]<28,"untimed native process budget")
                row=json.loads(run_leaf([str(directory/"capacity.exe"),str(tokenizer),str(path),str(cap)],
                                        env,15,directory,f"{case['id']}-capacity-{index}"))
                receipt["native_starts"]+=1
                require(row["capacity"]==cap and row["guard_ok"] is True and row["ids"]==ids[:cap],
                        "capacity prefix/guard contract")
            (directory/(case["id"]+".ids.u32le")).write_bytes(
                b"".join(struct.pack("<I",i) for i in ids))
            p=directory/(case["id"]+".ids.u32le");hashes[str(p)]=digest(p)
            receipt["cases"].append(dict(id=case["id"],role=case["role"],rendered=case["rendered"],
                utf8_bytes=case["bytes"],utf8_sha256=case["utf8_sha256"],token_count=n,
                ids=ids,ids_u32le_sha256=ids_sha(ids),capacity_checks=capacities))
        require(all(digest(p)==h for p,h in hashes.items()),"CPU preparation artifacts changed")
        receipt["files"]=hashes
        receipt["reference_control_plan"]=control_plan()
        receipt["passed"]=True
    except BaseException as error:
        receipt["failure"]=f"{type(error).__name__}: {error}"
        raise
    finally:
        (directory/"preparation.private.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    return receipt


def bootstrap(path):
    config=json.loads(Path(path).read_text(encoding="utf-8"))
    require(sys.stdin.buffer.readline().decode().strip()==config["nonce"],"CPU start fence")
    require(digest(config["command"][0])==config["executable_sha256"],"CPU executable identity")
    return subprocess.run(config["command"],stdin=subprocess.DEVNULL,
                          creationflags=subprocess.CREATE_NO_WINDOW).returncode


if __name__=="__main__":
    require(len(sys.argv)==3 and sys.argv[1]=="--cpu-child","CPU helper entry")
    sys.exit(bootstrap(sys.argv[2]))
