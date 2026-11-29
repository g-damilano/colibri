"""Sealed, object-only compiler adapter with independent exit/owned-Job evidence."""
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time

if __package__ in(None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import dory_tokenizer_baseline as base
from tools import dory_restore_cuda_compile as build
from tools import dory_restore_process_diagnostic as diagnostic
from tools import dory_nr4_g1_process as jobs
from tools import dory_nr4_desktop_screen as transport

require=base.require
OLD_SHA="038e620a4b7fa3cd9fe0e63c2d784fab55f700cd7074ab1c0eed062705137253"


def batch(setup,argv,marker):
    require(all(not any(c in str(s)for c in '"%!&|<>^\r\n')for s in(setup,marker,*argv)),
            "closed batch paths/arguments")
    return ('@echo off\ncall "'+str(setup)+'"\nif errorlevel 1 exit /b 1\n'+
            " ".join('"'+str(s)+'"'for s in argv)+
            '\nset "_DORY_COMPILER_EXIT=%ERRORLEVEL%"\n>"'+str(marker)+
            '" echo %_DORY_COMPILER_EXIT%\nexit /b %_DORY_COMPILER_EXIT%\n')


def compiler_status(marker):
    marker=Path(marker)
    if not marker.exists():return None
    raw=marker.read_bytes()
    require(len(raw)<=32 and re.fullmatch(rb"-?\d+\s*",raw)is not None,"numeric compiler exit marker")
    value=int(raw);require(-2147483648<=value<=4294967295,"Windows exit range")
    return value


def overall(compiler_exit,result):
    return (type(compiler_exit)is int and compiler_exit==0 and
            diagnostic.gate(result["leaf_exit"],result["bootstrap_exit"],
                result["active_after_grace"],result["timed_out"],result["cleanup_verified"])and
            result["files_released"]is True and result["logs_within_bounds"]is True)


def validate(packet):
    root=Path(packet["directory"]).resolve();home=Path(packet["home"]).resolve()
    require(packet["kind"]=="sealed_instrumentation_object_only"and
            packet["adapter_sha256"]==base.digest(__file__)and
            packet["python_sha256"]==base.digest(sys.executable),"adapter/interpreter/kind seal")
    old_path=home/"dory-restore-cuda-object-v2/compile.private.json"
    require(base.digest(old_path)==OLD_SHA,"historical build input seal")
    old=json.loads(old_path.read_text(encoding="utf-8"))
    for name,sha in old["staged_sha256"].items():
        require(base.digest(root/"source"/name)==sha,"exact instrumentation source snapshot")
    require(all(base.digest(f)==sha for f,sha in packet["files"].items()),"sealed compile input bytes")
    nvcc=home/"dory-cuda/cuda/bin/nvcc.exe";setup=home/"dory-msvc/setup_x64.cmd"
    require(packet["files"].get(str(nvcc))==old["files"][str(nvcc)]and
            packet["files"].get(str(setup))==old["files"][str(setup)],"historical tool entrypoint pins")
    argv=build.command(nvcc,root/"source/cuda_chain.cu",root/"cuda_chain_hooks.obj",root/"keep")
    require(packet["nvcc_argv"]==argv,"exact strict object-only command")
    script=root/"compile.private.cmd";marker=root/"compiler.exit.private.txt"
    require(script.read_text(encoding="utf-8")==batch(setup,argv,marker),"exact command wrapper/exit recorder")
    require(packet["command"]==[str(Path(os.environ["SystemRoot"])/"System32/cmd.exe"),
            "/d","/c",str(script)],"closed command wrapper invocation")
    return root,marker


def child(path):
    packet=json.loads(Path(path).read_text(encoding="utf-8"))
    require(sys.stdin.buffer.readline().decode().strip()==packet["nonce"],"private Job start fence")
    root,marker=validate(packet)
    code=subprocess.run(packet["command"],stdin=subprocess.DEVNULL,
                        creationflags=subprocess.CREATE_NO_WINDOW).returncode
    observed=dict(nonce=packet["nonce"],bootstrap_pid=os.getpid(),leaf_exit=code,
                  compiler_exit=compiler_status(marker))
    with(root/"leaf.private.json").open("x",encoding="utf-8")as f:json.dump(observed,f)
    return 0


def run(home,directory,*,authorized=False):
    require(authorized is True and sys.platform=="win32","explicit isolated compile-only authorization")
    home,directory=Path(home).resolve(),Path(directory).resolve()
    require(not directory.exists(),"fresh sealed compile directory")
    qualification=home/"dory-restore-process-diagnostic-v1/qualification.private.json"
    require(base.digest(qualification)=="b8ec4d2b2f36042fd8bcf5ec735881e227b3f6c1b0250f5334c4097d51c0dcbc",
            "qualified separate-status recorder")
    q=json.loads(qualification.read_text(encoding="utf-8"))
    require(all(base.digest(f)==s for f,s in q["files"].items()),"recorder/helper bindings")
    old_path=home/"dory-restore-cuda-object-v2/compile.private.json"
    require(base.digest(old_path)==OLD_SHA,"preserved failed build seal")
    old=json.loads(old_path.read_text(encoding="utf-8"))
    require(all(base.digest(f)==s for f,s in old["files"].items()),"same source/tool entrypoints")
    files=dict(old["files"]);files.update(q["files"])
    sources=[Path(__file__).resolve(),base.ROOT/"c/tests/test_dory_restore_sealed_compile.py",
             qualification,old_path]
    files.update({str(f):base.digest(f)for f in sources})
    directory.mkdir();src=directory/"source";src.mkdir();(directory/"keep").mkdir()
    staged,_=build.snapshot();build.stage_sources(staged,src)
    files.update({str(src/n):base.digest(src/n)for n in staged})
    nvcc=home/"dory-cuda/cuda/bin/nvcc.exe";setup=home/"dory-msvc/setup_x64.cmd"
    argv=build.command(nvcc,src/"cuda_chain.cu",directory/"cuda_chain_hooks.obj",directory/"keep")
    script=directory/"compile.private.cmd";marker=directory/"compiler.exit.private.txt"
    script.write_text(batch(setup,argv,marker),encoding="utf-8")
    files[str(script)]=base.digest(script)
    packet=dict(kind="sealed_instrumentation_object_only",home=str(home),directory=str(directory),
        nonce=secrets.token_hex(32),adapter_sha256=base.digest(__file__),
        python_sha256=base.digest(sys.executable),files=files,nvcc_argv=argv,
        command=[str(Path(os.environ["SystemRoot"])/"System32/cmd.exe"),"/d","/c",str(script)])
    validate(packet);config=directory/"start.private.json"
    config.write_text(json.dumps(packet,indent=2)+"\n",encoding="utf-8")
    env,_=base.clean_environment(nvcc)
    for key in("NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS","NVCC_CCBIN","CL","_CL_","LINK"):env.pop(key,None)
    out,err=directory/"stdout.private",directory/"stderr.private"
    result=dict(passed=False,scope="sealed instrumentation-only object build process evidence",
        compiler_exit=None,leaf_exit=None,bootstrap_exit=None,active_at_bootstrap_exit=None,
        active_after_grace=None,timed_out=False,forced_owned_cleanup=False,cleanup_verified=False,
        files_released=False,logs_within_bounds=False,native_backend_linked=False,
        backend_loads=0,GPU_runs=0,timing_runs=0,G1_selected=False,live_release_available=False,
        performance_qualified=False,files=files)
    process=job=None;deadline=time.monotonic()+240
    try:
        with out.open("xb")as stdout,err.open("xb")as stderr:
            process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"--compile-child",str(config)],
                stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,env=env,
                cwd=directory,creationflags=subprocess.CREATE_NO_WINDOW)
            job=jobs.assign_job(process.pid);require(job is not None,"private Job assignment")
            process.stdin.write((packet["nonce"]+"\n").encode());process.stdin.close()
            while process.poll()is None:
                require(out.stat().st_size<=8*1024*1024 and err.stat().st_size<=65536,"compile log bounds")
                remaining=deadline-time.monotonic()
                if remaining<=0:result["timed_out"]=True;break
                try:process.wait(timeout=min(.05,remaining))
                except subprocess.TimeoutExpired:pass
            result["bootstrap_exit"]=process.poll()
            if result["bootstrap_exit"]is not None:
                result["active_at_bootstrap_exit"]=jobs.job_active(job)
                end=min(deadline,time.monotonic()+.5)
                while jobs.job_active(job)and time.monotonic()<end:time.sleep(.01)
                result["active_after_grace"]=jobs.job_active(job)
            leaf=directory/"leaf.private.json"
            if leaf.exists():
                observed=json.loads(leaf.read_text(encoding="utf-8"))
                require(observed["nonce"]==packet["nonce"]and observed["bootstrap_pid"]==process.pid,
                        "independent leaf correlation")
                result.update(leaf_exit=observed["leaf_exit"],compiler_exit=observed["compiler_exit"])
    except Exception as exc:
        result["controller_error"]=str(exc)
    finally:
        try:
            if job is not None:
                result["forced_owned_cleanup"]=jobs.job_active(job)>0
                transport.terminate_job(job);job=None;result["cleanup_verified"]=True
        finally:
            if process is not None:
                if process.poll()is None:process.kill()
                process.wait(timeout=10)
                if process.stdin and not process.stdin.closed:process.stdin.close()
            try:
                transport.files_released([out,err,directory/"leaf.private.json",marker])
                result["files_released"]=True
            except Exception as exc:result["file_cleanup_error"]=str(exc)
            result["logs_within_bounds"]=(out.stat().st_size<=8*1024*1024 and err.stat().st_size==0)
            result["compiler_marker_recheck"]=compiler_status(marker)
            result["marker_matches_leaf"]=(result["compiler_exit"]==result["compiler_marker_recheck"])
            obj=directory/"cuda_chain_hooks.obj"
            result["object_sha256"]=base.digest(obj)if obj.exists()else None
            result["inputs_unchanged"]=all(base.digest(f)==s for f,s in files.items())
            result["passed"]=(overall(result["compiler_exit"],result)and result["marker_matches_leaf"]and
                              result["inputs_unchanged"]and result["object_sha256"]is not None and
                              "controller_error"not in result)
            result["decision"]="OBJECT_PROCESS_GATE_PASS_ONLY"if result["passed"]else"HOLD_FAILED_OBJECT_PROCESS_GATE"
            (directory/"compile.private.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return result


if __name__=="__main__":
    require(len(sys.argv)==3 and sys.argv[1]=="--compile-child","sealed compile child entry")
    sys.exit(child(sys.argv[2]))
