"""Offline object-only CUDA build of sealed instrumentation; never loads it."""
import json
import os
from pathlib import Path
import re
from tools import dory_tokenizer_baseline as base
from tools import dory_restore_hooks_build as hooks
from tools import dory_prefix_restore_launch_audit as audit
from tools import dory_packed_compiler_audit as assembly

ROOT=base.ROOT
require=base.require
SOURCES=("c/tools/dory_restore_cuda_compile.py","c/tests/test_dory_restore_cuda_compile.py")


def snapshot():
    staged=hooks.overlays()
    staged["dory_restore_native_hooks.h"]=(ROOT/hooks.SOURCES[0]).read_text(encoding="utf-8")
    original={}
    pending=list(staged)
    while pending:
        name=pending.pop()
        for dep in re.findall(r'^\s*#include\s+"([^"]+)"',staged[name],re.M):
            require("/"not in dep and "\\"not in dep and ".."not in dep,"flat local source closure")
            if dep in staged:continue
            path=ROOT/"c"/dep;require(path.is_file(),"local include closure: "+dep)
            staged[dep]=path.read_text(encoding="utf-8")
            original[str(path.resolve())]=base.digest(path);pending.append(dep)
    return staged,original


def command(nvcc,source,obj,keep):
    return [str(nvcc),"--use-local-env","-O3","-std=c++17","-ftz=false","-arch=sm_120",
            "-Werror","all-warnings","-Xcompiler=/W3,/WX,/MD",
            "-DCOLI_CUDA_BUILDING_DLL","-DDORY_RESTORE_NATIVE_HOOKS=1",
            "--keep","--keep-dir",str(keep),"-c",str(source),"-o",str(obj)]


def stage_sources(staged,src):
    for name,text in staged.items():
        path=src/name
        if name=="dory_restore_native_hooks.h":
            path.write_bytes((ROOT/hooks.SOURCES[0]).read_bytes())
        else:path.write_text(text,encoding="utf-8")


def run(home,directory):
    home,directory=Path(home).resolve(),Path(directory).resolve()
    require(not directory.exists(),"fresh isolated CUDA object build")
    old=home/"dory-restore-native-hooks-v1/build.private.json"
    require(base.digest(old)=="8fea9f5b8626fe64eb5f78af1edc6ac1ecc7ba85ab5250cde8a718c4bdd7049a",
            "E148 sealed hooks receipt")
    previous=json.loads(old.read_text(encoding="utf-8"))
    require(all(base.digest(f)==s for f,s in previous["files"].items()),"E148 source/compiler bindings")
    staged,dependencies=snapshot()
    tools={
        "nvcc":home/"dory-cuda/cuda/bin/nvcc.exe",
        "setup":home/"dory-msvc/setup_x64.cmd",
        "cl":home/"dory-msvc/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/cl.exe",
        "cuobjdump":home/"dory-compiler-audit-v1/cuda_cuobjdump/bin/cuobjdump.exe",
        "nvdisasm":home/"dory-compiler-audit-v1/cuda_nvdisasm/bin/nvdisasm.exe",
    }
    require(base.digest(tools["cuobjdump"])==audit.TOOL_SHA and
            base.digest(tools["nvdisasm"])=="c94359c1682abcf51610020cc22bb6485a216da687e7b89201229ff6b522d44c",
            "qualified offline inspectors")
    files=dict(previous["files"]);files.update(dependencies);files[str(old)]=base.digest(old)
    files.update({str((ROOT/f).resolve()):base.digest(ROOT/f)for f in SOURCES})
    files.update({str(p):base.digest(p)for p in tools.values()})
    directory.mkdir(exist_ok=False);src=directory/"source";src.mkdir()
    stage_sources(staged,src)
    require(all(base.digest(src/n)==s for n,s in previous["sealed_overlay_sha256"].items())and
            base.digest(src/"dory_restore_native_hooks.h")==previous["hook_header_sha256"],
            "exact E148 native overlay bytes")
    keep=directory/"keep";keep.mkdir();obj=directory/"cuda_chain_hooks.obj"
    cmd=command(tools["nvcc"],src/"cuda_chain.cu",obj,keep)
    script=directory/"compile.private.cmd"
    script.write_text('@echo off\ncall "'+str(tools["setup"])+'"\nif errorlevel 1 exit /b 1\n'+
                      " ".join('"'+s+'"'for s in cmd)+"\nexit /b %errorlevel%\n",encoding="utf-8")
    receipt=dict(passed=False,scope="offline instrumentation-only CUDA chain object build,not linked harness",
        files=files,command=cmd,staged_sha256={n:base.digest(src/n)for n in staged},
        native_backend_linked=False,backend_loads=0,GPU_runs=0,timing_runs=0,
        G1_selected=False,live_release_available=False,performance_qualified=False)
    try:
        env,_=base.clean_environment(tools["nvcc"])
        removed=[]
        for key in("NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS","NVCC_CCBIN","CL","_CL_","LINK"):
            if key in env:removed.append(key);env.pop(key)
        receipt["removed_compiler_environment_keys"]=removed
        base.run_leaf([str(Path(os.environ["SystemRoot"])/"System32/cmd.exe"),"/d","/c",str(script)],
                      env,240,directory,"compile")
        require(obj.is_file()and obj.stat().st_size>0,"nonempty CUDA object")
        env["PATH"]=str(tools["nvdisasm"].parent)+os.pathsep+str(tools["cuobjdump"].parent)+os.pathsep+env["PATH"]
        ptx=base.run_leaf([str(tools["cuobjdump"]),"--dump-ptx",str(obj)],env,30,directory,"ptx").decode()
        syms=audit.symbols(ptx)
        sass=base.run_leaf([str(tools["cuobjdump"]),"--dump-sass","--function",",".join(syms.values()),str(obj)],
                           env,60,directory,"sass").decode()
        rows=audit.analyze(ptx,sass,syms)
        prior_path=home/"dory-prefix-restore-launch-audit-v3/audit.private.json"
        require(base.digest(prior_path)=="70d14b605ab8e96a7645d344ac036c88ed218fba54f0451ad8a6df91d4b75b1b",
                "prior matched-image comparison")
        prior=json.loads(prior_path.read_text(encoding="utf-8"))
        by_name={r["name"]:r for r in prior["kernels"]}
        comparisons={r["name"]:r["encoding_sha256"]==by_name[r["name"]]["encoding_sha256"]for r in rows}
        receipt.update(passed=True,native_CUDA_object_compiled=True,
            object_sha256=base.digest(obj),kernels=rows,
            prior_kernel_encoding_equal=comparisons,
            ptx_sha256=base.digest(directory/"ptx.stdout.private"),
            sass_sha256=base.digest(directory/"sass.stdout.private"),
            decision="CUDA_OBJECT_COMPILED_NO_LINK_PAIR_OR_EXECUTION_QUALIFICATION")
        require(all(base.digest(f)==s for f,s in files.items()),"unchanged build input bindings")
    except Exception as exc:
        receipt["error"]=str(exc);raise
    finally:
        (directory/"compile.private.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    return receipt
