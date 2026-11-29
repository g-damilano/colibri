"""Read-only bounded control-applicability review; never changes build settings."""
import json
from pathlib import Path
import re
from tools import dory_tokenizer_baseline as base

require=base.require
ROOT=base.ROOT
VARIABLES=("VSCMD_SKIP_SENDTELEMETRY","VSTEL_OPT_OUT")


def setup_facts(text):
    lines=[x.strip()for x in text.splitlines()if x.strip()]
    return dict(environment_assignments_only=all(x.lower()=="@echo off"or
                x.lower().startswith('set "')for x in lines),
        invokes_VsDevCmd=bool(re.search(r"\bvsdevcmd(?:\.bat)?\b",text,re.I)),
        invokes_vcvars=bool(re.search(r"\bvcvars\w*(?:\.bat)?\b",text,re.I)),
        referenced_control_names=[v for v in VARIABLES if v.lower()in text.lower()])


def literal_probe(data):
    require(type(data)is bytes and len(data)<=128*1024*1024,"bounded binary read")
    return {v:dict(ASCII=data.count(v.encode()),UTF16LE=data.count(v.encode("utf-16le")))
            for v in VARIABLES}


def decision():
    return dict(documented_applicable_per_build_control_established=False,
        targeted_change_qualified=False,compile_retry_allowed=False,
        registry_changes_allowed=False,executable_removal_allowed=False,
        compiler_attempts=0,GPU_runs=0,timing_runs=0,G1_selected=False,
        live_release_available=False,
        decision="DEFER_COMPILE_NO_APPLICABLE_DOCUMENTED_CONTROL_ESTABLISHED")


def run(home,directory):
    home,directory=Path(home).resolve(),Path(directory).resolve()
    require(not directory.exists(),"fresh read-only control review")
    prior=home/"dory-restore-identity-compile-v1/build/compile.private.json"
    require(base.digest(prior)=="a8b891d54512bfdd3e6df639c302c75f8b1f4a8d1c31b4af64322c79b5f92976",
            "observed residual receipt identity")
    old=json.loads(prior.read_text(encoding="utf-8"))
    setup=home/"dory-msvc/setup_x64.cmd"
    require(base.digest(setup)==old["files"][str(setup)],"unchanged actual setup")
    tools=home/"dory-msvc/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64"
    files={str(prior):base.digest(prior),str(setup):base.digest(setup)}
    probes={}
    for name in("cl.exe","c1.dll","c1xx.dll","c2.dll","vctip.exe"):
        path=tools/name
        require(path.stat().st_size<=128*1024*1024,"bounded named toolchain input")
        data=path.read_bytes();files[str(path)]=base.digest(path);probes[name]=literal_probe(data)
    require(files[str(tools/"cl.exe")]==old["files"][str(tools/"cl.exe")]and
            files[str(tools/"vctip.exe")]=="c344a9dba77c62d271abb0a982486cfc9ae26b1f96dda6f5ec02703ff55526e6",
            "same observed compiler/residual file identities")
    for name in("c/tools/dory_vctip_control_review.py","c/tests/test_dory_vctip_control_review.py"):
        path=(ROOT/name).resolve();files[str(path)]=base.digest(path)
    result=dict(passed=True,scope="read-only local setup/literal evidence,not runtime opt-out proof",
        files=files,setup=setup_facts(setup.read_text(encoding="utf-8")),
        literal_probes=probes,absence_does_not_prove_no_control=True,**decision())
    directory.mkdir()
    (directory/"review.private.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    require(all(base.digest(p)==sha for p,sha in files.items()),"review inputs unchanged")
    return result
