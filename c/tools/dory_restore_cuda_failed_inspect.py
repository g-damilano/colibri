"""Offline diagnostic of a failed-build object. Never upgrades the build gate."""
import json
import os
from pathlib import Path
from tools import dory_tokenizer_baseline as base
from tools import dory_prefix_restore_launch_audit as audit
from tools import dory_packed_compiler_audit as assembly

require=base.require


def disposition(gate_passed,encoding_equal):
    require(gate_passed is False,"this diagnostic cannot approve a build")
    return dict(build_gate_passed=False,all_seven_device_encodings_equal=all(encoding_equal.values()),
                native_build_qualified=False,G1_selected=False,live_release_available=False)


def run(home,directory):
    home,directory=Path(home).resolve(),Path(directory).resolve()
    require(not directory.exists(),"fresh failed-object inspection directory")
    root=home/"dory-restore-cuda-object-v2";failed=root/"compile.private.json";obj=root/"cuda_chain_hooks.obj"
    require(base.digest(failed)=="038e620a4b7fa3cd9fe0e63c2d784fab55f700cd7074ab1c0eed062705137253"and
            base.digest(obj)=="32f25e3497426a44fa81471a9407f21b188249837597883728868dec8ce2884b",
            "exact failed build receipt/object")
    old=json.loads(failed.read_text(encoding="utf-8"));require(old["passed"]is False,"failed build preserved")
    require(all(base.digest(f)==s for f,s in old["files"].items()),"failed-build input identity")
    require(all(base.digest(root/"source"/n)==s for n,s in old["staged_sha256"].items()),
            "failed-build source snapshot intact")
    tool=home/"dory-compiler-audit-v1/cuda_cuobjdump/bin/cuobjdump.exe"
    disasm=home/"dory-compiler-audit-v1/cuda_nvdisasm/bin/nvdisasm.exe"
    require(base.digest(tool)==audit.TOOL_SHA and
            base.digest(disasm)=="c94359c1682abcf51610020cc22bb6485a216da687e7b89201229ff6b522d44c",
            "qualified offline tools")
    prior=home/"dory-prefix-restore-launch-audit-v3/audit.private.json"
    require(base.digest(prior)=="70d14b605ab8e96a7645d344ac036c88ed218fba54f0451ad8a6df91d4b75b1b",
            "matched qualified-image kernel receipt")
    known={r["name"]:r for r in json.loads(prior.read_text(encoding="utf-8"))["kernels"]}
    directory.mkdir(exist_ok=False);env,_=base.clean_environment(tool)
    env["PATH"]=str(disasm.parent)+os.pathsep+env["PATH"]
    # The full PTX dump exceeded the existing log cap. Do not enlarge that cap:
    # inspect only the seven prior named functions, using complete SASS encodings.
    sass=base.run_leaf([str(tool),"--dump-sass","--function",
                       ",".join(r["symbol"]for r in known.values()),str(obj)],
                       env,60,directory,"sass").decode()
    rows=[]
    for name,old_kernel in known.items():
        parts=assembly.sass_functions(sass,old_kernel["symbol"])
        require(len(parts)==1,"one object definition for "+name)
        ins=assembly.instructions(parts[0])
        rows.append(dict(name=name,symbol=old_kernel["symbol"],instruction_slots=len(ins),
                         encoding_sha256=assembly.encoding_hash(ins)))
    equal={r["name"]:r["encoding_sha256"]==known[r["name"]]["encoding_sha256"]for r in rows}
    r=dict(passed=True,scope="offline failed-build diagnostic only",kernels=rows,encoding_equal=equal,
        build_error=old["error"],GPU_runs=0,timing_runs=0,backend_loads=0,native_backend_linked=False,
        object_sha256=base.digest(obj),failed_receipt_sha256=base.digest(failed),
        source_seal_intact=True,object_PTX_dump_qualified=False,
        sass_sha256=base.digest(directory/"sass.stdout.private"),**disposition(False,equal))
    r["files"]=dict(old["files"]);r["files"].update({str(f):base.digest(f)for f in(failed,obj,prior,Path(__file__).resolve())})
    (directory/"inspection.private.json").write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    require(all(base.digest(f)==s for f,s in r["files"].items()),"diagnostic inputs unchanged")
    return r
