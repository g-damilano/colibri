"""Sealed reference-only CPU recorder adapter;no measurements on import/default."""
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import statistics
import struct
import subprocess
import sys
import time

try:
    from . import dory_tokenizer_baseline as baseline
    from . import dory_nr4_g1_process as process
    from . import dory_nr4_desktop_screen as transport
    from . import dory_nr4_g1_linked as linked
except ImportError:
    import dory_tokenizer_baseline as baseline
    import dory_nr4_g1_process as process
    import dory_nr4_desktop_screen as transport
    import dory_nr4_g1_linked as linked

PLAN_SHA="fd8d92dfee69b896f9d501729fd14871138b46ce14a6cc8c7d426bf3ed1b5401"
PREP_SHA="e5775e2b93a2395bb6ee32e2371b4a56b86fa00cbc5ffbc25fe3995f7152eb26"
SWITCH="--dory-tokenizer-reference-qpc-v1"
SOURCES=("c/tests/dory_tokenizer_qpc.c","c/tests/dory_tokenizer_qpc.h","c/tools/dory_tokenizer_qpc.py",
         "c/tools/dory_nr4_g1_process.py","c/tools/dory_nr4_desktop_screen.py",
         "c/tools/dory_nr4_g1_linked.py")
BUILD_SOURCES=SOURCES[:2]+("c/tok.h","c/json.h","c/tok_unicode.h",
                          "c/tok_unicode_o200k.h","c/tok_unicode_deepseek.h")
require=baseline.require
digest=baseline.digest


def plan():
    p=baseline.control_plan()
    require(hashlib.sha256((json.dumps(p,sort_keys=True,separators=(",",":"))+"\n").encode()).hexdigest()
            ==PLAN_SHA,"sealed CPU reference plan")
    return p


def files_ok(files):
    require(files and all(Path(p).is_absolute() and digest(p)==h for p,h in files.items()),
            "CPU reference artifact identity")


def build(compiler,directory):
    """Compile only.Never start the resulting real-clock executable."""
    compiler=Path(compiler).resolve();directory=Path(directory).resolve()
    directory.mkdir(exist_ok=False)
    worker=directory/"worker.exe"
    env,removed=baseline.clean_environment(compiler)
    files={str((baseline.ROOT/f).resolve()):digest(baseline.ROOT/f) for f in BUILD_SOURCES}
    files[str(compiler)]=digest(compiler)
    command=[str(compiler),*baseline.FLAGS,str((baseline.ROOT/SOURCES[0]).resolve()),
             "-o",str(worker),"-lm"]
    baseline.run_leaf(command,env,60,directory,"build")
    files_ok(files)
    receipt=dict(kind="dory_cpu_reference_qpc_build",command=command,files=files,
                 worker=str(worker),worker_sha256=digest(worker),imports=qpc_imports(worker),
                 removed_environment=removed,executed=False)
    (directory/"build.private.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    return receipt


def verify_build(path,worker):
    r=json.loads(Path(path).read_text(encoding="utf-8"))
    require(r["kind"]=="dory_cpu_reference_qpc_build" and r["executed"] is False and
            r["worker"]==worker and r["worker_sha256"]==digest(worker),"recorder build linkage")
    files_ok(r["files"])
    require(all(str((baseline.ROOT/f).resolve()) in r["files"] for f in BUILD_SOURCES),
            "recorder compile dependency bindings")
    require(r["command"]==[r["command"][0],*baseline.FLAGS,
            str((baseline.ROOT/SOURCES[0]).resolve()),"-o",worker,"-lm"] and
            r["command"][0] in r["files"],"fixed reference compiler command")
    require(r["imports"]==qpc_imports(worker),"recorder import linkage")
    return r


def qpc_imports(binary):
    """Read PE64 imports,not arbitrary string presence;reject synthetic-clock images."""
    linked.pe_executable(binary);data=Path(binary).read_bytes()
    at=struct.unpack_from("<I",data,60)[0]
    sections=struct.unpack_from("<H",data,at+6)[0]
    optional_size=struct.unpack_from("<H",data,at+20)[0]
    optional=at+24;table=optional+optional_size
    def offset(rva,count):
        for i in range(sections):
            _,address,size,raw=struct.unpack_from("<IIII",data,table+40*i+8)
            if address<=rva and rva-address+count<=size:
                p=raw+rva-address
                require(p+count<=len(data),"PE import raw bound")
                return p
        raise ValueError("PE import RVA not backed")
    def name(rva):
        p=offset(rva,1);end=data.find(b"\0",p,min(len(data),p+1024))
        require(end>p,"PE bounded import name")
        return data[p:end].decode("ascii")
    rva,size=struct.unpack_from("<II",data,optional+120)
    require(rva and 20<=size<=65536,"PE import directory bound")
    imports={}
    for i in range(min(size//20,1024)):
        descriptor=struct.unpack_from("<IIIII",data,offset(rva+20*i,20))
        if not any(descriptor):break
        original,_,_,dll,thunk=descriptor
        functions=set()
        for j in range(4096):
            value=struct.unpack_from("<Q",data,offset((original or thunk)+8*j,8))[0]
            if not value:break
            if not value&(1<<63):functions.add(name(value+2))
        else:raise ValueError("PE unterminated import thunks")
        imports[name(dll).lower()]=functions
    else:raise ValueError("PE unterminated import descriptors")
    require({"QueryPerformanceCounter","QueryPerformanceFrequency"}<=imports.get("kernel32.dll",set()),
            "real QPC imports required")
    require(not any("cuda" in dll for dll in imports),"CPU image must not import CUDA")
    return {dll:sorted(functions) for dll,functions in imports.items()}


def verify(identity):
    p=plan()
    require(identity["kind"]=="dory_cpu_reference_qpc" and identity["plan_sha256"]==PLAN_SHA,
            "CPU reference identity kind/plan")
    files_ok(identity["files"])
    prep_path=identity["preparation"]
    require(prep_path in identity["files"] and digest(prep_path)==PREP_SHA,"frozen untimed preparation")
    prep=json.loads(Path(prep_path).read_text(encoding="utf-8"))
    require(prep["passed"] and prep["tokenizer_sha256"]==baseline.TOKENIZER_SHA and
            prep["reference_control_plan"]==p,"untimed correctness/plan prerequisite")
    require(all(identity["files"].get(f)==h for f,h in prep["files"].items()),"all34preparation bindings")
    require(identity["worker"] in identity["files"] and
            all(str((baseline.ROOT/f).resolve()) in identity["files"] for f in SOURCES) and
            str(Path(sys.executable).resolve()) in identity["files"],
            "recorder PE/source bindings")
    linked.pe_executable(identity["worker"])
    qpc_imports(identity["worker"])
    require(identity["build_receipt"] in identity["files"],"recorder build receipt binding")
    built=verify_build(identity["build_receipt"],identity["worker"])
    require(all(identity["files"].get(f)==h for f,h in built["files"].items()),
            "recorder complete build inputs")
    require(set(identity["schedules"])=={w["id"] for w in p["workers"]},"four CPU schedules")
    for w in p["workers"]:
        path=identity["schedules"][w["id"]]
        expected=bytes(ord("0") if q["orientation"]=="ABBA" else ord("1") for q in w["schedule"])
        require(path in identity["files"] and Path(path).read_bytes()==expected,"exact CPU native schedule")
    return prep


def prepare_identity(preparation,worker,directory):
    preparation,worker,directory=map(lambda x:Path(x).resolve(),(preparation,worker,directory))
    require(digest(preparation)==PREP_SHA,"original untimed receipt")
    prep=json.loads(preparation.read_text(encoding="utf-8"));files_ok(prep["files"])
    directory.mkdir(exist_ok=False)
    files=dict(prep["files"]);files[str(preparation)]=PREP_SHA;files[str(worker)]=digest(worker)
    build_path=worker.parent/"build.private.json"
    built=verify_build(build_path,str(worker))
    files.update(built["files"]);files[str(build_path)]=digest(build_path)
    for source in SOURCES:
        path=(baseline.ROOT/source).resolve();files[str(path)]=digest(path)
    files[str(Path(sys.executable).resolve())]=digest(sys.executable)
    schedules={}
    for w in plan()["workers"]:
        path=directory/(w["id"]+".schedule")
        path.write_bytes(bytes(ord("0") if q["orientation"]=="ABBA" else ord("1") for q in w["schedule"]))
        files[str(path)]=digest(path);schedules[w["id"]]=str(path)
    identity=dict(kind="dory_cpu_reference_qpc",plan_sha256=PLAN_SHA,preparation=str(preparation),
                  worker=str(worker),build_receipt=str(build_path),schedules=schedules,files=files)
    verify(identity)
    (directory/"identity.private.json").write_text(json.dumps(identity,indent=2)+"\n",encoding="utf-8")
    return identity


def validate_command(command,files):
    require(type(command) is list and len(command)==7 and all(type(v) is str for v in command) and
            command[1]==SWITCH and command[2] in {w["id"] for w in plan()["workers"]},
            "closed CPU reference command")
    require(set(files)=={command[0],*command[3:]} and Path(command[0]).suffix==".exe",
            "closed CPU reference inputs")
    files_ok(files)
    require(files[command[3]]==baseline.TOKENIZER_SHA,"actual serving tokenizer")
    prep=json.loads((baseline.ROOT/
        "docs/experiments/dory-native/cpu-tokenization-preparation-result.json").read_text(encoding="utf-8"))
    w=next(w for w in plan()["workers"] if w["id"]==command[2])
    case=next(c for c in prep["cases"] if c["id"]==w["case"])
    require(files[command[4]]==case["utf8_sha256"] and files[command[5]]==case["ids_u32le_sha256"],
            "frozen complete CPU input/IDs")
    schedule=bytes(ord("0") if q["orientation"]=="ABBA" else ord("1") for q in w["schedule"])
    require(Path(command[6]).read_bytes()==schedule,"CPU command schedule")


def invoke(command,directory,campaign_deadline):
    require(sys.platform=="win32" and time.monotonic()<campaign_deadline,"CPU release platform/deadline")
    files={f:digest(f) for f in [command[0],*command[3:]]}
    validate_command(command,files)
    directory=Path(directory).resolve();directory.mkdir(exist_ok=False)
    out,err=directory/"stdout.private",directory/"stderr.private"
    nonce=secrets.token_hex(32);config=directory/"request.private.json"
    config.write_text(json.dumps(dict(command=command,files=files,nonce=nonce)),encoding="utf-8")
    start=time.monotonic();deadline=min(campaign_deadline,start+40);child=job=None
    try:
        with out.open("xb") as stdout,err.open("xb") as stderr:
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"--child",str(config)],
                stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,cwd=directory,
                creationflags=subprocess.CREATE_NO_WINDOW)
            job=process.assign_job(child.pid)
            require(job is not None,"CPU recorder Job assignment")
            require(time.monotonic()<deadline,"CPU deadline before nonce release")
            child.stdin.write((nonce+"\n").encode());child.stdin.close()
            while True:
                require(out.stat().st_size<=131072 and err.stat().st_size<=65536,"CPU recorder log bound")
                remaining=deadline-time.monotonic();require(remaining>0,"CPU recorder timeout")
                try:code=child.wait(timeout=min(.025,remaining));break
                except subprocess.TimeoutExpired:pass
            drain=min(deadline,time.monotonic()+.5)
            while process.job_active(job) and time.monotonic()<drain:time.sleep(.01)
            require(code==0 and process.job_active(job)==0,"CPU recorder exit/descendant cleanup")
    finally:
        try:
            if job is not None:transport.terminate_job(job)
        finally:
            if child is not None:
                if child.poll() is None:child.kill()
                child.wait(timeout=10)
                if child.stdin and not child.stdin.closed:child.stdin.close()
            transport.files_released([out,err])
    require(time.monotonic()<deadline and err.stat().st_size==0 and out.stat().st_size<=131072,
            "CPU final logs/deadline")
    files_ok(files)
    return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]


def normalize(spec,rows):
    require(type(rows) is list and len(rows)>=6 and rows[0]["kind"]=="identity" and
            rows[-1]["kind"]=="end","CPU native framing")
    h,footer=rows[0],rows[-1]
    count,size=(22,125) if spec["case"]=="short" else (1047,5108)
    expected=dict(worker=spec["id"],case=spec["case"],module="reference",input_bytes=size,
                  token_count=count,capacity=size+64,warmup_encodes=8,qpc_calibration_reads=1025,
                  ids_match=True,guards_ok=True)
    require(all(type(h.get(k)) is type(v) and h[k]==v for k,v in expected.items()),
            "CPU identity/count/guard")
    for key in ("qpc_frequency","qpc_min_positive_ticks","qpc_last_before_batches"):
        require(type(h[key]) is int and h[key]>0,"CPU integer clock header")
    frequency=h["qpc_frequency"]
    require(h["qpc_min_positive_ticks"]/frequency<=1e-6,"CPU clock granularity")
    batches=[];stopped=False;previous=h["qpc_last_before_batches"]
    for row in rows[1:-1]:
        if row["kind"]=="stop":
            require(not stopped and row["decision"]=="INVALID_REFERENCE_NOISE","CPU stop kind")
            stopped=True;continue
        require(not stopped and row["kind"]=="batch" and len(batches)<32,"CPU batch ordering/count")
        q,b=divmod(len(batches),4)
        require(all(type(row[k]) is int for k in ("quartet","batch","encodes")) and
                row["quartet"]==q and row["batch"]==b and row["encodes"]==64 and
                row["ids_match"] is True and row["guards_ok"] is True and
                all(row[k]==v for k,v in spec["schedule"][q].items()),"CPU schedule/IDs/guard")
        begin,end=row["begin_ticks"],row["end_ticks"]
        require(type(begin) is int and type(end) is int and previous<=begin<end,"CPU monotonic raw ticks")
        elapsed=(end-begin)*1000./frequency
        require(.25<=elapsed<=2000.,"CPU batch timer bound")
        batches.append(elapsed);previous=end
    require(batches and len(batches)%4==0,"CPU complete quartet")
    gains=[]
    for q in range(len(batches)//4):
        t=batches[4*q:4*q+4];outer=(math.log(t[0])+math.log(t[3]))/2
        inner=(math.log(t[1])+math.log(t[2]))/2
        gains.append(-math.expm1(-(outer-inner if spec["schedule"][q]["orientation"]=="ABBA" else inner-outer)))
    maximum=max(map(abs,gains));median=statistics.median(map(abs,gains))
    drift=(abs(statistics.median(batches[16:])/statistics.median(batches[:16])-1)
           if len(batches)==32 else None)
    violations=[i for i,g in enumerate(gains) if abs(g)>.02]
    noisy=bool(violations) or (len(gains)==8 and (median>.01 or drift>.05))
    require((not violations or violations==[len(gains)-1]) and
            stopped==noisy and (stopped or len(batches)==32),"CPU first-noise stop provenance")
    require(all(type(footer[k]) is int for k in ("encodes","batches","quartets","candidate_encodes")) and
            footer["module"]=="reference" and footer["candidate_encodes"]==0 and
            footer["encodes"]==8+64*len(batches) and footer["batches"]==len(batches) and
            footer["quartets"]==len(gains) and type(footer["measured_seconds"]) in (int,float) and
            math.isfinite(footer["measured_seconds"]) and
            abs(footer["measured_seconds"]-sum(batches)/1000)<1e-9,"CPU work/time accounting")
    result=dict(decision="INVALID_REFERENCE_NOISE" if noisy else "VALID_REFERENCE_BLOCK",
                encodes=footer["encodes"],measured_seconds=sum(batches)/1000,batch_ms=batches,
                max_absolute_reduction=maximum,median_absolute_reduction=median,
                early_late_median_drift=drift,candidate_timing_allowed=False,performance_qualified=False)
    if not noisy:result["ms_per_encode_median"]=statistics.median(batches)/64
    return result


def run(identity,directory,*,authorized=False):
    require(authorized is True,"explicit CPU reference measurement release required")
    require(sys.platform=="win32","Windows CPU recorder")
    prep=verify(identity);p=plan();directory=Path(directory).resolve();directory.mkdir(exist_ok=False)
    deadline=time.monotonic()+180
    receipt=dict(passed=False,reference_controls_qualified=False,starts=0,workers=[],records=[],
                 plan_sha256=PLAN_SHA,identity=identity,
                 candidate_timing_allowed=False,performance_qualified=False,GPU_runs=0)
    try:
        for spec in p["workers"]:
            require(time.monotonic()<deadline and receipt["starts"]<4,"CPU campaign bounds")
            verify(identity);root=Path(identity["preparation"]).parent
            tokenizer=next(f for f,h in prep["files"].items() if h==baseline.TOKENIZER_SHA)
            command=[identity["worker"],SWITCH,spec["id"],tokenizer,str(root/(spec["case"]+".utf8")),
                     str(root/(spec["case"]+".ids.u32le")),identity["schedules"][spec["id"]]]
            receipt["starts"]+=1
            rows=invoke(command,directory/spec["id"],deadline)
            require(time.monotonic()<deadline,"CPU deadline after worker")
            verify(identity)
            result=normalize(spec,rows)
            receipt["workers"].append(result);receipt["records"].append(rows)
            require(sum(w["encodes"] for w in receipt["workers"])<=8224 and
                    sum(w["measured_seconds"] for w in receipt["workers"])<=160.,"CPU cumulative work")
            (directory/"result.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
            if result["decision"]!="VALID_REFERENCE_BLOCK":
                receipt["decision"]=result["decision"];break
        else:
            require(time.monotonic()<deadline,"CPU final deadline")
            receipt["passed"]=receipt["reference_controls_qualified"]=True
            receipt["decision"]="REFERENCE_CONTROLS_VALID_COMPONENT_ONLY"
        return receipt
    except BaseException as error:
        receipt["decision"]="INVALID_RUN";receipt["failure"]=f"{type(error).__name__}: {error}"
        raise
    finally:
        (directory/"result.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")


def bootstrap(path):
    config=json.loads(Path(path).read_text(encoding="utf-8"))
    require(sys.stdin.buffer.readline().decode().strip()==config["nonce"],"CPU reference nonce fence")
    validate_command(config["command"],config["files"])
    env=dict(os.environ,PATH=str(Path(os.environ["SystemRoot"])/"System32"))
    return subprocess.run(config["command"],stdin=subprocess.DEVNULL,env=env,
                          creationflags=subprocess.CREATE_NO_WINDOW).returncode


if __name__=="__main__":
    require(len(sys.argv)==3 and sys.argv[1]=="--child","CPU recorder helper entry")
    sys.exit(bootstrap(sys.argv[2]))
