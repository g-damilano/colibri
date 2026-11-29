"""Real CPU-only identity qualification and deterministic compile-adapter overlay."""
import importlib.util
import json
from pathlib import Path
import secrets
import subprocess
import sys
import time
from tools import dory_tokenizer_baseline as base
from tools import dory_owned_job_identity as identity
from tools import dory_nr4_g1_process as jobs
from tools import dory_nr4_desktop_screen as transport

require=base.require
FIXTURE='''import sys,pathlib,threading
sys.stdin.buffer.readline()
pathlib.Path(sys.argv[1]).write_text("ready")
threading.Event().wait()
'''


def qualify(directory):
    directory=Path(directory).resolve();require(not directory.exists(),"fresh CPU identity qualification")
    directory.mkdir();ready=directory/"ready.private";out=directory/"stdout.private";err=directory/"stderr.private"
    process=job=foreign=None;result=dict(passed=False,compiler_attempts=0,GPU_runs=0,timing_runs=0,G1_selected=False)
    try:
        with out.open("xb")as stdout,err.open("xb")as stderr:
            process=subprocess.Popen([sys.executable,"-c",FIXTURE,str(ready)],
                stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
            job=jobs.assign_job(process.pid);require(job is not None,"private CPU fixture Job")
            generation=identity.bootstrap_generation(process.pid,job)
            process.stdin.write((secrets.token_hex(32)+"\n").encode());process.stdin.close()
            deadline=time.monotonic()+10
            while not ready.exists():
                require(process.poll()is None and time.monotonic()<deadline,"CPU fixture ready fence")
                time.sleep(.01)
            snapshot=identity.collect(job,generation)
            require(snapshot["complete"]and any(r["pid"]==process.pid and
                    r["on_disk_sha256"]==base.digest(sys.executable)for r in snapshot["members"]),
                    "actual owned process generation/executable identity")
            foreign=subprocess.Popen([sys.executable,"-c","import threading;threading.Event().wait()"],
                stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW)
            class Guard(identity.Windows):
                image_calls=0
                def image(self,h):self.image_calls+=1;return super().image(h)
            api=Guard();rejected=identity.identify(foreign.pid,job,generation,api)
            require(rejected.get("reason")=="NOT_IN_OWNED_JOB"and api.image_calls==0,
                    "actual nonmember fixture refused before image access")
            result.update(snapshot=snapshot,owner_generation=generation,
                          nonmember_fixture_rejected_before_image=True,passed=True)
    finally:
        try:
            if job is not None:transport.terminate_job(job);result["owned_cleanup_verified"]=True
        except Exception as exc:result.update(passed=False,cleanup_error=str(exc))
        for own in(process,foreign):
            if own is not None:
                if own.poll()is None:own.terminate()
                own.wait(timeout=10)
                if own.stdin and not own.stdin.closed:own.stdin.close()
        result["own_nonmember_fixture_cleaned"]=foreign is not None
        try:transport.files_released([out,err,ready]);result["files_released"]=True
        except Exception as exc:result.update(passed=False,file_cleanup_error=str(exc))
        paths=[Path(__file__).resolve(),Path(identity.__file__).resolve(),
               base.ROOT/"c/tests/test_dory_owned_job_identity.py",Path(sys.executable).resolve()]
        result["files"]={str(p):base.digest(p)for p in paths}
        (directory/"qualification.private.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return result


def adapter_source():
    source=base.ROOT/"c/tools/dory_restore_sealed_compile.py"
    receipt=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-restore-sealed-compile-v1\compile.private.json")
    require(base.digest(receipt)=="7e1b1402216f1123a381c4898d846abac9b2dc135c5221063b0d8dd4b7f2cabf",
            "unchanged E151 controller receipt")
    sealed=json.loads(receipt.read_text(encoding="utf-8"))
    require(base.digest(source)==sealed["files"][str(source.resolve())],"reviewed E151 adapter source")
    text=source.read_text(encoding="utf-8")
    patches=[
        ('sys.path.insert(0,str(Path(__file__).resolve().parents[1]))',
         "sys.path.insert(0,"+repr(str(base.ROOT/"c"))+")"),
        ("from tools import dory_nr4_g1_process as jobs",
         "from tools import dory_owned_job_identity as identity\nfrom tools import dory_nr4_g1_process as jobs"),
        ("process=job=None;deadline=time.monotonic()+240",
         "process=job=None;owner_generation=None;deadline=time.monotonic()+240"),
        ('job=jobs.assign_job(process.pid);require(job is not None,"private Job assignment")',
         'job=jobs.assign_job(process.pid);require(job is not None,"private Job assignment")\n'
         '            owner_generation=identity.bootstrap_generation(process.pid,job)'),
        ('result["forced_owned_cleanup"]=jobs.job_active(job)>0',
         'result["owned_members_before_cleanup"]=identity.collect(job,owner_generation)\n'
         '                result["forced_owned_cleanup"]=jobs.job_active(job)>0'),
        ('files.update({str(f):base.digest(f)for f in sources})',
         'files.update({str(f):base.digest(f)for f in sources})\n'
         '    files[str(Path(identity.__file__).resolve())]=base.digest(identity.__file__)'),
        ('"controller_error"not in result)',
         '"controller_error"not in result and\n'
         '                              result.get("owned_members_before_cleanup",{}).get("complete")is True)'),
    ]
    for old,new in patches:
        require(text.count(old)==1,"one reviewed collector insertion anchor")
        text=text.replace(old,new)
    return text


def compile_once(home,directory,qualification):
    home,directory=Path(home).resolve(),Path(directory).resolve();qualification=Path(qualification).resolve()
    q=json.loads(qualification.read_text(encoding="utf-8"))
    require(q["passed"]is True and q["owned_cleanup_verified"]and
            all(base.digest(f)==s for f,s in q["files"].items()),"CPU-qualified owned collector")
    require(not directory.exists(),"fresh collector adapter directory")
    directory.mkdir();path=directory/"sealed_compile_with_identity.py"
    path.write_text(adapter_source(),encoding="utf-8")
    spec=importlib.util.spec_from_file_location("sealed_compile_identity",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    result=module.run(home,directory/"build",authorized=True)
    envelope=dict(qualification_sha256=base.digest(qualification),adapter_sha256=base.digest(path),
        generator_sha256=base.digest(__file__),collector_sha256=base.digest(identity.__file__),
        compile_receipt_sha256=base.digest(directory/"build/compile.private.json"),
        G1_selected=False,live_release_available=False)
    (directory/"collector-adapter.private.json").write_text(json.dumps(envelope,indent=2)+"\n",encoding="utf-8")
    return result
