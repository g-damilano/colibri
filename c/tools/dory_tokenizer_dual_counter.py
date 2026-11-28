"""Reference-only dual-counter build and synthetic Job qualification adapter.

No live measurement release: run() always denies,even after CPU tests pass.
"""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

try:
    from tools import dory_tokenizer_cycle_proposal as proposal
    from tools import dory_tokenizer_qpc as prior
except ImportError:
    import dory_tokenizer_cycle_proposal as proposal
    import dory_tokenizer_qpc as prior

baseline=prior.baseline
require=baseline.require
digest=baseline.digest
PLAN_SHA="113e94c205c4d57561e0816252697142b13430f5064f91aaf2117e8f36493ca6"
SOURCE="c/tests/dory_tokenizer_dual_counter.c"
ADAPTER="c/tools/dory_tokenizer_dual_counter.py"
BUILD_SOURCES=(SOURCE,"c/tok.h","c/json.h","c/tok_unicode.h",
               "c/tok_unicode_o200k.h","c/tok_unicode_deepseek.h")
SWITCH="--dory-reference-dual-v1"


def run(*args,**kwargs):
    raise ValueError("dual-counter live execution disabled;qualification is not diagnostic release")


def plan():
    require(proposal.validate_plan(proposal.proposal())==PLAN_SHA,"sealed dual-counter proposal")
    return proposal.proposal()


def build(compiler,directory):
    plan();compiler=Path(compiler).resolve();directory=Path(directory).resolve()
    directory.mkdir(exist_ok=False);worker=directory/"worker.exe"
    files={str((baseline.ROOT/f).resolve()):digest(baseline.ROOT/f)for f in BUILD_SOURCES}
    files[str(compiler)]=digest(compiler)
    env,_=baseline.clean_environment(compiler)
    command=[str(compiler),*baseline.FLAGS,str((baseline.ROOT/SOURCE).resolve()),"-o",str(worker),"-lm"]
    baseline.run_leaf(command,env,60,directory,"build");prior.files_ok(files)
    imports=prior.qpc_imports(worker)
    require({"QueryThreadCycleTime","GetCurrentThreadId"}<=set(imports.get("kernel32.dll",[])),
            "real owned-thread counter imports")
    r=dict(kind="reference_dual_counter_build",plan_sha256=PLAN_SHA,files=files,command=command,
           worker=str(worker),executable_sha256=digest(worker),imports=imports,executed=False)
    (directory/"build.private.json").write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    return r


def prepare_identity(old_identity,g1_receipt,build_receipt,directory):
    old_identity,g1_receipt,build_receipt=map(lambda p:Path(p).resolve(),
                                           (old_identity,g1_receipt,build_receipt))
    plan()
    require(digest(old_identity)=="4cd04c8ccdfdce3dd8e4e885daf7eba54fac14b63b7840c1aa085103579d8174",
            "old frozen48file seal")
    old=json.loads(old_identity.read_text(encoding="utf-8"));prior.verify(old)
    require(digest(g1_receipt)=="a07654b446f432084486c5e1d127402fa4115c4626289fa079acc1cceb187f75",
            "retained isolated G1 receipt")
    built=json.loads(build_receipt.read_text(encoding="utf-8"));prior.files_ok(built["files"])
    require(built["kind"]=="reference_dual_counter_build" and built["executed"] is False and
            built["plan_sha256"]==PLAN_SHA and digest(built["worker"])==built["executable_sha256"],
            "real dual-counter build provenance")
    require(built["command"]==[built["command"][0],*baseline.FLAGS,
            str((baseline.ROOT/SOURCE).resolve()),"-o",built["worker"],"-lm"] and
            all(str((baseline.ROOT/f).resolve())in built["files"]for f in BUILD_SOURCES) and
            built["command"][0]in built["files"],"closed dual-counter build command/dependencies")
    imports=prior.qpc_imports(built["worker"])
    require(imports==built["imports"] and {"QueryThreadCycleTime","GetCurrentThreadId"}<=
            set(imports.get("kernel32.dll",[])),"real dual-counter imports bound")
    files=dict(old["files"]);files.update(built["files"]);files[built["worker"]]=built["executable_sha256"]
    for p in (old_identity,g1_receipt,build_receipt,Path(__file__).resolve(),Path(proposal.__file__).resolve()):
        files[str(p)]=digest(p)
    prior.files_ok(files);directory=Path(directory).resolve();directory.mkdir(exist_ok=False)
    identity=dict(kind="reference_dual_counter_identity",plan_sha256=PLAN_SHA,files=files,
                  execution_enabled=False,candidate_timing_allowed=False)
    (directory/"identity.private.json").write_text(json.dumps(identity,indent=2)+"\n",encoding="utf-8")
    return identity


def validate_command(command,files):
    p=plan()
    require(type(command)is list and len(command)==6 and all(type(x)is str for x in command) and
            command[1]==SWITCH and command[2]in{w["id"]for w in p["workers"]},"closed reference command")
    require(set(files)=={command[0],*command[3:]},"closed reference artifacts")
    prior.files_ok(files);prior.linked.pe_executable(command[0])
    require(files[command[3]]==baseline.TOKENIZER_SHA,"qualified actual tokenizer")
    public=json.loads((baseline.ROOT/
        "docs/experiments/dory-native/cpu-tokenization-preparation-result.json").read_text(encoding="utf-8"))
    case_name=next(w["case"]for w in p["workers"]if w["id"]==command[2])
    c=next(c for c in public["cases"]if c["id"]==case_name)
    require(files[command[4]]==c["utf8_sha256"] and files[command[5]]==c["ids_u32le_sha256"],
            "exact frozen input/complete IDs")


def normalize(command,rows):
    spec=next(w for w in plan()["workers"]if w["id"]==command[2])
    require(len(rows)>=3 and rows[0]["kind"]=="header" and rows[-1]["kind"]=="end" and
            all(r["kind"]=="batch"for r in rows[1:-1]),"dual-counter frame")
    result=proposal.replay_worker(spec,rows[0],rows[1:-1]);footer=rows[-1]
    require(footer["decision"]==result["decision"] and type(footer["encodes"])is int and
            footer["encodes"]==result["max_encodes_consumed"] and
            type(footer["observed_batches"])is int and footer["observed_batches"]==len(rows)-2 and
            type(footer["candidate_encodes"])is int and footer["candidate_encodes"]==0,
            "native counter/work/stop provenance")
    return result


def synthetic_manifest(path,command):
    r=json.loads(Path(path).read_text(encoding="utf-8"));prior.files_ok(r["files"])
    require(r["kind"]=="synthetic_counters_and_encoder" and r["executable"]==command[0] and
            r["files"][command[0]]==digest(command[0]) and
            r["files"].get(str((baseline.ROOT/SOURCE).resolve()))==digest(baseline.ROOT/SOURCE),
            "synthetic-only qualification provenance")
    # A real recorder receipt cannot be used to accidentally release counters.
    try:prior.qpc_imports(command[0])
    except ValueError as error:require(str(error)=="real QPC imports required","valid synthetic PE imports")
    else:raise ValueError("real-clock image forbidden during CPU qualification")
    return r


def qualify_invoke(manifest,command,directory,campaign_deadline):
    """Only source-bound synthetic counter+encoder image,never the real build."""
    require(sys.platform=="win32" and time.monotonic()<campaign_deadline,"qualification platform/deadline")
    synthetic_manifest(manifest,command)
    files={f:digest(f)for f in [command[0],*command[3:]]};validate_command(command,files)
    directory=Path(directory).resolve();directory.mkdir(exist_ok=False)
    out,err=directory/"stdout.private",directory/"stderr.private"
    nonce=secrets.token_hex(32);request=directory/"request.private.json"
    request.write_text(json.dumps(dict(manifest=str(Path(manifest).resolve()),command=command,files=files,nonce=nonce)),
                       encoding="utf-8")
    child=job=None;deadline=min(campaign_deadline,time.monotonic()+15)
    try:
        with out.open("xb")as stdout,err.open("xb")as stderr:
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"--qualification-child",str(request)],
                stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,cwd=directory,
                creationflags=subprocess.CREATE_NO_WINDOW)
            job=prior.process.assign_job(child.pid);require(job is not None,"dual-counter Job assignment")
            require(time.monotonic()<deadline,"deadline before nonce")
            child.stdin.write((nonce+"\n").encode());child.stdin.close()
            while True:
                require(out.stat().st_size<=131072 and err.stat().st_size<=65536,"dual-counter log bound")
                remaining=deadline-time.monotonic();require(remaining>0,"dual-counter timeout")
                try:code=child.wait(timeout=min(.025,remaining));break
                except subprocess.TimeoutExpired:pass
            drain=min(deadline,time.monotonic()+.5)
            while prior.process.job_active(job)and time.monotonic()<drain:time.sleep(.01)
            require(code==0 and prior.process.job_active(job)==0,"dual-counter exit/descendant cleanup")
    finally:
        try:
            if job is not None:prior.transport.terminate_job(job)
        finally:
            if child is not None:
                if child.poll()is None:child.kill()
                child.wait(timeout=10)
                if child.stdin and not child.stdin.closed:child.stdin.close()
            prior.transport.files_released([out,err])
    require(time.monotonic()<deadline and err.stat().st_size==0 and out.stat().st_size<=131072,
            "dual-counter final logs/deadline")
    prior.files_ok(files);synthetic_manifest(manifest,command)
    rows=[json.loads(line)for line in out.read_text(encoding="utf-8").splitlines()]
    normalize(command,rows);return rows


def bootstrap(path):
    r=json.loads(Path(path).read_text(encoding="utf-8"))
    require(sys.stdin.buffer.readline().decode().strip()==r["nonce"],"dual-counter nonce fence")
    synthetic_manifest(r["manifest"],r["command"]);validate_command(r["command"],r["files"])
    env=dict(os.environ,PATH=str(Path(os.environ["SystemRoot"])/"System32"))
    return subprocess.run(r["command"],stdin=subprocess.DEVNULL,env=env,
                          creationflags=subprocess.CREATE_NO_WINDOW).returncode


if __name__=="__main__":
    require(len(sys.argv)==3 and sys.argv[1]=="--qualification-child","closed qualification helper")
    sys.exit(bootstrap(sys.argv[2]))
