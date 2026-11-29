"""CPU-only owned-Job recorder qualification. No compiler/CUDA launch interface."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

if __package__ in(None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import dory_tokenizer_baseline as base
from tools import dory_nr4_g1_process as jobs
from tools import dory_nr4_desktop_screen as transport

require=base.require
MODES=("zero","nonzero","descendant","timeout")
FIXTURE=r'''
import os,subprocess,sys,threading
mode=sys.argv[1]
if mode=="nonzero":sys.exit(7)
if mode=="descendant":
    p=subprocess.Popen([sys.executable,"-c","import threading;threading.Event().wait()"],
        stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
    print("owned_descendant",p.pid,flush=True);os._exit(0)
if mode=="timeout":threading.Event().wait()
sys.exit(0)
'''


def gate(leaf_exit,bootstrap_exit,active_after_grace,timed_out,cleanup_verified):
    return (type(leaf_exit)is int and leaf_exit==0 and
            type(bootstrap_exit)is int and bootstrap_exit==0 and
            type(active_after_grace)is int and active_after_grace==0 and
            timed_out is False and cleanup_verified is True)


def child(config):
    packet=json.loads(Path(config).read_text(encoding="utf-8"))
    require(sys.stdin.buffer.readline().decode().strip()==packet["nonce"],"Job start fence")
    require(base.digest(__file__)==packet["recorder_sha256"]and
            base.digest(sys.executable)==packet["python_sha256"],"exact recorder/interpreter")
    require(packet["mode"]in MODES,"closed CPU fixture mode")
    code=subprocess.run([sys.executable,"-c",FIXTURE,packet["mode"]],
                        stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW).returncode
    # Persist leaf status independently; bootstrap success cannot hide leaf failure.
    result=dict(nonce=packet["nonce"],mode=packet["mode"],leaf_exit=code,bootstrap_pid=os.getpid())
    with Path(packet["leaf_receipt"]).open("x",encoding="utf-8")as f:json.dump(result,f)
    return 0


def run_fixture(mode,directory,*,authorized=False):
    require(authorized is True and sys.platform=="win32"and mode in MODES,
            "explicit CPU fixture qualification only")
    directory=Path(directory).resolve();require(not directory.exists(),"fresh diagnostic fixture directory")
    directory.mkdir();nonce=secrets.token_hex(32)
    packet=dict(mode=mode,nonce=nonce,recorder_sha256=base.digest(__file__),
                python_sha256=base.digest(sys.executable),leaf_receipt=str(directory/"leaf.private.json"))
    config=directory/"start.private.json";config.write_text(json.dumps(packet),encoding="utf-8")
    out,err=directory/"stdout.private",directory/"stderr.private"
    result=dict(mode=mode,leaf_exit=None,bootstrap_exit=None,
                active_at_bootstrap_exit=None,active_after_grace=None,
                timed_out=False,forced_owned_cleanup=False,cleanup_verified=False,
                files_released=False,gate_passed=False)
    process=job=None;deadline=time.monotonic()+(1.5 if mode=="timeout"else 10)
    try:
        with out.open("xb")as stdout,err.open("xb")as stderr:
            process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"--fixture-child",str(config)],
                stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
            job=jobs.assign_job(process.pid);require(job is not None,"private Job assignment")
            process.stdin.write((nonce+"\n").encode());process.stdin.close()
            try:process.wait(timeout=max(.01,deadline-time.monotonic()))
            except subprocess.TimeoutExpired:result["timed_out"]=True
            result["bootstrap_exit"]=process.poll()
            if result["bootstrap_exit"]is not None:
                result["active_at_bootstrap_exit"]=jobs.job_active(job)
                end=min(deadline,time.monotonic()+.5)
                while jobs.job_active(job)and time.monotonic()<end:time.sleep(.01)
                result["active_after_grace"]=jobs.job_active(job)
            leaf=Path(packet["leaf_receipt"])
            if leaf.exists():
                observed=json.loads(leaf.read_text(encoding="utf-8"))
                require(observed["nonce"]==nonce and observed["mode"]==mode and
                        observed["bootstrap_pid"]==process.pid,"owned leaf receipt correlation")
                result["leaf_exit"]=observed["leaf_exit"]
    finally:
        try:
            if job is not None:
                result["forced_owned_cleanup"]=jobs.job_active(job)>0
                # Existing helper terminates only this private Job and verifies zero.
                transport.terminate_job(job);job=None;result["cleanup_verified"]=True
        finally:
            if process is not None:
                if process.poll()is None:process.kill()
                process.wait(timeout=10)
                if process.stdin and not process.stdin.closed:process.stdin.close()
            transport.files_released([out,err,Path(packet["leaf_receipt"])])
            result["files_released"]=True
            result["gate_passed"]=gate(result["leaf_exit"],result["bootstrap_exit"],
                result["active_after_grace"],result["timed_out"],result["cleanup_verified"])
            (directory/"result.private.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    require(out.stat().st_size<=65536 and err.stat().st_size==0,"bounded CPU fixture logs")
    return result


def four_worker_proposal(plan):
    require(plan["execution_enabled"]is False and plan["max_private_process_starts"]==4,
            "unchanged disabled plan budget")
    groups=[]
    for copy in plan["synthetic_blocks"]["copy_k"]:
        for fused in plan["synthetic_blocks"]["fused_attention"]:
            groups.append(dict(id=f"copy{copy}-fused{fused}",copy_k=copy,fused=fused,
                roles=["reference","candidate"],synthetic_paired_cases=18,
                actual_model_paired_cases=8 if(copy,fused)==("1","1")else 0))
    require(len(groups)==4 and sum(g["synthetic_paired_cases"]for g in groups)==72 and
            sum(g["actual_model_paired_cases"]for g in groups)==8,"four-worker paired-case accounting")
    return dict(execution_enabled=False,G1_selected=False,groups=groups,max_worker_starts=4,
        pair_design="one sealed controller/worker image with distinct full/selective host entry points",
        image_pairing_rule="prospective source/entry-point identities,not false distinct worker hashes",
        native_router_qualified=False,old_artifact_pins_changed=False,
        conditions=["immutable flags per process","two disjoint state generations",
            "one owning host thread and compute stream","capture native phase role at submission",
            "do not add waits between intended pending operations",
            "seal observed entry-point dispatch and trusted init/load envelope",
            "old single-role start export must not be reused as a paired router"])


def qualify(directory):
    directory=Path(directory).resolve();require(not directory.exists(),"fresh CPU recorder qualification")
    directory.mkdir()
    cases=[run_fixture(m,directory/m,authorized=True)for m in MODES]
    expected={"zero":True,"nonzero":False,"descendant":False,"timeout":False}
    require(all(r["gate_passed"]is expected[r["mode"]]and r["cleanup_verified"]and
                r["files_released"]for r in cases),"actual owned process discriminator outcomes")
    require(cases[1]["leaf_exit"]==7 and cases[1]["bootstrap_exit"]==0,
            "leaf failure separated from successful bootstrap")
    require(cases[2]["leaf_exit"]==0 and cases[2]["bootstrap_exit"]==0 and
            cases[2]["active_after_grace"]>0,"owned descendant separated from clean exit")
    plan_path=base.ROOT/"docs/experiments/dory-native/prefix-selective-restore-g1-plan.json"
    require(base.digest(plan_path)=="a7d7712983d66d5a9974c056efafc694350b513094793290c5e615d6cf5ba076",
            "sealed E146 plan unchanged")
    proposal=four_worker_proposal(json.loads(plan_path.read_text(encoding="utf-8")))
    paths=[Path(__file__).resolve(),base.ROOT/"c/tests/test_dory_restore_process_diagnostic.py",
           Path(sys.executable).resolve(),plan_path,
           Path(jobs.__file__).resolve(),Path(transport.__file__).resolve()]
    from tools import dory_boundary_controller
    paths.append(Path(dory_boundary_controller.__file__).resolve())
    r=dict(passed=True,scope="CPU fixture process recorder and disabled four-worker design",
        cases=cases,proposal=proposal,files={str(p):base.digest(p)for p in paths},
        historical_compile_cause="UNKNOWN_NOT_RETROACTIVELY_INFERRED",
        compiler_attempts=0,GPU_runs=0,timing_runs=0,G1_selected=False,
        live_release_available=False,native_router_qualified=False)
    (directory/"qualification.private.json").write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    require(all(base.digest(p)==sha for p,sha in r["files"].items()),"unchanged qualification inputs")
    return r


if __name__=="__main__":
    require(len(sys.argv)==3 and sys.argv[1]=="--fixture-child","CPU fixture entry only")
    sys.exit(child(sys.argv[2]))
