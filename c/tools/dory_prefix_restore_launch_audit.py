"""Offline matched-image dependency audit; never loads backend or invokes CUDA."""
import json
import os
from pathlib import Path
import re
import subprocess
from tools import dory_tokenizer_baseline as base
from tools import dory_packed_compiler_audit as assembly

ROOT=base.ROOT
require=base.require
DLL_SHA="1233173adb8c987526e8358b19b8b29b30f29c50bd54548b86ddabc40252f33c"
PTX_SHA="0431690516c8fe427e04c2a34f74a096820f5c4913189b5acbc18dbcebc53b25"
TOOL_SHA="fb19c775d1055f62734a444f08e1ef9c0108abdbe0c948501347f036dda1f714"
NAMES=("dory_scores_kernel","dory_attention_fused_kernel","dory_softmax_kernel",
       "dory_values_kernel","cc_copy_k","cc_regions_k","cc_copy_grid_k")
SOURCES=("c/tools/dory_prefix_restore_launch_audit.py","c/tests/test_dory_prefix_restore_launch_audit.py",
         "c/tools/dory_packed_compiler_audit.py","c/backend_gpu_compat.h","c/cuda_chain.cu",
         "c/dory_cuda_attention.cuh","c/dory_prefix.h",
         "docs/experiments/dory-native/prefix-selective-restore-g1-plan.json",
         "docs/experiments/dory-native/installed-advancements-deployment.json",
         "docs/experiments/dory-native/packed-compiler-g0.json")
PLAN=ROOT/SOURCES[7]


def symbols(ptx):
    names=re.findall(r"\.entry ([^\s(]+)\(",ptx)
    result={}
    for name in NAMES:
        candidates={s for s in names if s.startswith("_Z"+str(len(name))+name)}
        require(len(candidates)==1,"unique matched-image kernel: "+name)
        result[name]=candidates.pop()
    return result


def analyze(ptx,sass,syms):
    result=[]
    for name,sym in syms.items():
        parts=assembly.ptx_functions(ptx,sym)
        require(len(parts)==1,"single PTX definition for selected image kernel")
        bodies=assembly.sass_functions(sass,sym)
        require(len(bodies)==1,"single SASS definition for selected image kernel")
        ins=assembly.instructions(bodies[0])
        # This SM120 image lowers PTX griddepcontrol.wait to SASS ACQBULK.
        waits=sum(r["opcode"] in("GRIDDEPCONTROL.WAIT","ACQBULK")for r in ins)
        ptx_wait=parts[0].count("griddepcontrol.wait")
        require(waits==ptx_wait,"PTX/SASS dependency wait agreement")
        result.append(dict(name=name,symbol=sym,PTX_waits=ptx_wait,SASS_waits=waits,
            explicit_release_count=parts[0].count("griddepcontrol.launch_dependents"),
            wait_opcodes=[r["opcode"]for r in ins if r["opcode"]in("GRIDDEPCONTROL.WAIT","ACQBULK")],
            instruction_slots=len(ins),encoding_sha256=assembly.encoding_hash(ins)))
    return result


def validate_plan(p):
    require(p["execution_enabled"]is False and p["candidate_timing_allowed"]is False and
            p["G1_selected"]is False,"plan is disabled/correctness-only")
    require(p["native_variant"]["COLI_CUDA_PDL"]=="0"and
            p["native_variant"]["graphs"]=="off"and p["native_variant"]["owner"]=="exclusive",
            "explicit ordinary-stream-only variant")
    require(set(p["synthetic_blocks"]["cache"])=={"per_loop","last_loop"}and
            p["synthetic_blocks"]["copy_k"]==["0","1"]and
            p["synthetic_blocks"]["fused_attention"]==["0","1"],"dispatch coverage")
    require(p["max_synthetic_cases"]==72 and p["max_actual_model_cases"]==8 and
            p["max_actual_model_forward_tokens"]==16384,"finite correctness bounds")
    require(set(p["coverage"])>=set(("batching","repeated_restore","resave","resize",
                                   "cancellation","partial_enqueue_failure","deferred_failure")),
            "required lifecycle coverage")
    require(p["compare"]["complete_buffers_bitwise"]is True and
            p["compare"]["absolute_error_max"]==.001 and p["compare"]["RMSE_max"]==.0001 and
            p["compare"]["cosine_min"]==.99999999 and
            p["compare"]["zero_norm_cosine"]=="undefined_not_pass",
            "preserved correctness gates")


def run(home,directory,*,retained_sass=None):
    home=Path(home).resolve();directory=Path(directory).resolve()
    require(not directory.exists(),"fresh offline-audit directory")
    image=home/"dory-serial-packed-v1/coli_cuda.dll"
    ptxpath=home/"dory-compiler-audit-v1/matched-packed.ptx.txt"
    tool=home/"dory-compiler-audit-v1/cuda_cuobjdump/bin/cuobjdump.exe"
    disasm=home/"dory-compiler-audit-v1/cuda_nvdisasm/bin/nvdisasm.exe"
    for f,want in((image,DLL_SHA),(ptxpath,PTX_SHA),(tool,TOOL_SHA),
                 (disasm,"c94359c1682abcf51610020cc22bb6485a216da687e7b89201229ff6b522d44c")):
        require(base.digest(f)==want,"frozen offline artifact identity")
    plan=json.loads(PLAN.read_text(encoding="utf-8"));validate_plan(plan)
    files={str((ROOT/f).resolve()):base.digest(ROOT/f)for f in SOURCES}
    files.update({str(f):base.digest(f)for f in(image,ptxpath,tool,disasm)})
    if retained_sass is not None:
        retained_sass=Path(retained_sass).resolve()
        require(base.digest(retained_sass)=="bc95748109bca24905e4739985e684c931a7e55655e3c2105912feadd38a890b",
                "exact successful v2 disassembly output reused,not tool retry")
        files[str(retained_sass)]=base.digest(retained_sass)
    equivalence={}
    for f in SOURCES[3:7]:
        old=subprocess.check_output(["git","show","1af3c5d520790325569f32a3d5819bd95fb7194b:"+f],cwd=ROOT)
        equal=old.replace(b"\r\n",b"\n")==(ROOT/f).read_bytes().replace(b"\r\n",b"\n")
        require(equal,"qualified native source equality")
        equivalence[f]=equal
    ptx=ptxpath.read_text(encoding="utf-8");syms=symbols(ptx)
    directory.mkdir(exist_ok=False)
    receipt=dict(passed=False,scope="offline matched-image code,not dynamic launch observation",
                 files=files,native_source_equivalence=equivalence,
                 GPU_runs=0,timing_runs=0,serving_requests=0,backend_loads=0,builds=0,
                 G1_selected=False,performance_qualified=False)
    try:
        env,_=base.clean_environment(tool)
        env["PATH"]=str(disasm.parent)+os.pathsep+env["PATH"]
        if retained_sass is None:
            data=base.run_leaf([str(tool),"--dump-sass","--function",",".join(syms.values()),str(image)],
                               env,60,directory,"sass")
            sass_path=directory/"sass.stdout.private"
        else:
            data=retained_sass.read_bytes();sass_path=retained_sass
        require(b"arch = sm_120" in data,"scoped SM120 SASS lowering")
        rows=analyze(ptx,data.decode("utf-8"),syms)
        require(all(r["SASS_waits"]==(0 if r["name"].startswith("dory_")else 1)for r in rows),
                "expected image wait disposition")
        require(ptx.count("griddepcontrol.launch_dependents")==0,"no explicit release in retained PTX")
        receipt.update(kernels=rows,
            SASS_sha256=base.digest(sass_path),
            retained_disassembly_reused=retained_sass is not None,
            whole_retained_PTX_explicit_releases=0,
            current_installed_effective_PDL="UNKNOWN_NOT_OBSERVED",
            isolated_plan_variant="PDL0_ORDINARY_COMPUTE_STREAM",
            PDL1_admitted=False,decision="PDL1_DEPENDENCY_PROOF_INSUFFICIENT_PIN_DISABLED_G1_PLAN_TO_PDL0")
        require(all(base.digest(f)==h for f,h in files.items()),"unchanged audited inputs")
        receipt["passed"]=True
    except Exception as exc:
        receipt["error"]=str(exc)
        raise
    finally:
        (directory/"audit.private.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    return receipt
