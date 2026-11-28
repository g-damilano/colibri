"""Default-deny single-use reference diagnostic controller. No implicit release."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import dory_tokenizer_dual_counter as dual

require=dual.require
digest=dual.digest
SEAL_SHA="313dbbae074bb493ddb0a4b1fbedb8e2de9a68d94dbc05d39b40a3b239eed32c"
BUILD_SHA="a17c5ee201a964332e50f5eb214048fc7293cf1228e20af508c11ba26868fc0e"
IMAGE_SHA="df8ea0df3bddb118df8c834d068bfba19b383d4018179481e432b943bff5cf9e"
EXPERIMENT="EXP-CPU-TOKENIZE-LIVE-CONTROLLER-001"
QUALIFICATION="docs/experiments/dory-native/tokenizer-live-controller-result.json"


def verify(path):
    path=Path(path).resolve()
    require(digest(path)==SEAL_SHA,"pinned55file identity")
    identity=json.loads(path.read_text(encoding="utf-8"))
    dual.prior.files_ok(identity["files"]);dual.plan()
    require(identity["kind"]=="reference_dual_counter_identity" and
            identity["plan_sha256"]==dual.PLAN_SHA and len(identity["files"])==55 and
            identity["execution_enabled"]is False and identity["candidate_timing_allowed"]is False,
            "historical disabled seal preserved")
    def unique(h):
        paths=[p for p,v in identity["files"].items()if v==h]
        require(len(paths)==1,"unique bound artifact")
        return paths[0]
    original=unique("4cd04c8ccdfdce3dd8e4e885daf7eba54fac14b63b7840c1aa085103579d8174")
    old=json.loads(Path(original).read_text(encoding="utf-8"));prep=dual.prior.verify(old)
    require(all(identity["files"].get(f)==h for f,h in old["files"].items()),"original48file inclusion")
    build_path=unique(BUILD_SHA);built=json.loads(Path(build_path).read_text(encoding="utf-8"))
    require(built["kind"]=="reference_dual_counter_build" and built["executed"]is False and
            built["plan_sha256"]==dual.PLAN_SHA and built["executable_sha256"]==IMAGE_SHA and
            identity["files"].get(built["worker"])==IMAGE_SHA and
            all(identity["files"].get(f)==h for f,h in built["files"].items()),
            "exact reference image/build linkage")
    require(built["command"]==[built["command"][0],*dual.baseline.FLAGS,
            str((dual.baseline.ROOT/dual.SOURCE).resolve()),"-o",built["worker"],"-lm"] and
            built["command"][0]in old["files"],"qualified compiler/closed reference command")
    require(dual.prior.qpc_imports(built["worker"])==built["imports"] and
            {"QueryThreadCycleTime","GetCurrentThreadId"}<=set(built["imports"]["kernel32.dll"]),
            "bound counter imports")
    unique("a07654b446f432084486c5e1d127402fa4115c4626289fa079acc1cceb187f75")
    return dict(identity=identity,prep=prep,worker=built["worker"],build_path=build_path)


def qualified_sources():
    p=dual.baseline.ROOT/QUALIFICATION
    r=json.loads(p.read_text(encoding="utf-8"))
    require(r["experiment_id"]==EXPERIMENT and r["controller_CPU_qualified"]is True and
            r["live_diagnostic_released"]is False and r["sealed_identity_sha256"]==SEAL_SHA and
            r["candidate_timing_allowed"]is False,"published CPU controller qualification")
    sources=r["source_sha256"]
    require({"c/tools/dory_tokenizer_live_controller.py","c/tests/test_dory_tokenizer_live_controller.py",
             "c/tests/test_dory_tokenizer_dual_counter.py","c/tests/dory_dual_counter_fake_windows.h",
             "c/tests/test_dory_tokenizer_cycle_proposal.py"}<=sources.keys(),"qualification source/test coverage")
    require(sources.get("c/tools/dory_tokenizer_live_controller.py")==digest(__file__),
            "qualified controller source")
    for f,h in sources.items():require(digest(dual.baseline.ROOT/f)==h,"qualified source/test identity")
    return {str((dual.baseline.ROOT/f).resolve()):h for f,h in sources.items()}


def claim_path(bound):
    # Derived from the immutable build,not caller-selected output or seal copy.
    return Path(bound["build_path"]).parent/"release-identity"/"single-diagnostic.claim.private.json"


def command_for(bound,spec):
    prep=bound["prep"]
    tokenizer=next(f for f,h in prep["files"].items()if h==dual.baseline.TOKENIZER_SHA)
    # Frozen vectors/bytes come from the exact preparation,not arbitrary names.
    root=Path(next(f for f,h in bound["identity"]["files"].items()
                   if h==dual.prior.PREP_SHA)).parent
    return [bound["worker"],dual.SWITCH,spec["id"],tokenizer,
            str(root/(spec["case"]+".utf8")),str(root/(spec["case"]+".ids.u32le"))]


def persist(directory,receipt):
    tmp=directory/"receipt.next.private.json"
    with tmp.open("x",encoding="utf-8")as f:
        f.write(json.dumps(receipt,indent=2)+"\n")
    os.replace(tmp,directory/"receipt.private.json")


def validate_packet(packet):
    require({"controller_files","command","files"}<=packet.keys(),"closed release packet")
    dual.prior.files_ok(packet["controller_files"])
    require(packet["controller_files"].get(str(Path(__file__).resolve()))==digest(__file__),
            "child controller source binding")
    if "qualification_manifest"in packet:
        dual.synthetic_manifest(packet["qualification_manifest"],packet["command"])
        dual.validate_command(packet["command"],packet["files"])
        return None
    require({"identity_path","seal_sha256","plan_sha256","claim","campaign_directory","worker_directory"}
            <=packet.keys(),"explicit claimed live release")
    require(packet["controller_files"]==qualified_sources(),"published qualified child sources")
    bound=verify(packet["identity_path"])
    require(packet["seal_sha256"]==SEAL_SHA and packet["plan_sha256"]==dual.PLAN_SHA,
            "child identity/plan")
    specs=dual.plan()["workers"];commands=[command_for(bound,w)for w in specs]
    require(packet["command"]in commands,
            "reference-only exact worker command")
    require(Path(packet["claim"]).resolve()==claim_path(bound).resolve(),"canonical single-use campaign claim")
    claim=json.loads(Path(packet["claim"]).read_text(encoding="utf-8"))
    campaign=Path(packet["campaign_directory"]).resolve()
    ordinal=commands.index(packet["command"])
    require(claim["experiment_id"]==EXPERIMENT and claim["seal_sha256"]==SEAL_SHA and
            claim["controller_files"]==packet["controller_files"] and Path(claim["output"]).resolve()==campaign,
            "claimed release scope")
    require(Path(packet["worker_directory"]).resolve()==campaign/specs[ordinal]["id"],
            "owned worker directory")
    receipt=json.loads((campaign/"receipt.private.json").read_text(encoding="utf-8"))
    require(receipt["decision"]=="INVALID_RUN" and receipt["diagnostic_complete"]is False and
            receipt["release_pending"]is True and
            receipt["worker_attempts"]==ordinal+1 and len(receipt["results"])==ordinal and
            all(r["decision"]=="DIAGNOSTIC_BLOCK_COMPLETE"for r in receipt["results"]),
            "no restart/out-of-order/post-failure release")
    dual.validate_command(packet["command"],packet["files"])
    return bound


def invoke(packet,directory,deadline):
    """Live Job path;only run() can supply the qualified pinned packet."""
    start=time.monotonic();deadline=min(deadline,start+15)
    validate_packet(packet)
    directory=Path(directory).resolve()
    if "qualification_manifest"not in packet:
        require(directory==Path(packet["worker_directory"]).resolve(),"live invocation owned directory")
    directory.mkdir(exist_ok=False)
    out,err=directory/"stdout.private",directory/"stderr.private"
    nonce=secrets.token_hex(32);request=directory/"request.private.json"
    packet=dict(packet,nonce=nonce)
    request.write_text(json.dumps(packet),encoding="utf-8")
    child=job=None
    try:
        with out.open("xb")as stdout,err.open("xb")as stderr:
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"--child",str(request)],
                stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,cwd=directory,
                creationflags=subprocess.CREATE_NO_WINDOW)
            job=dual.prior.process.assign_job(child.pid);require(job is not None,"live Job assignment")
            require(time.monotonic()<deadline,"live deadline before nonce")
            child.stdin.write((nonce+"\n").encode());child.stdin.close()
            while True:
                require(out.stat().st_size<=131072 and err.stat().st_size<=65536,"live log bound")
                remaining=deadline-time.monotonic();require(remaining>0,"live worker timeout")
                try:code=child.wait(timeout=min(.025,remaining));break
                except subprocess.TimeoutExpired:pass
            drain=min(deadline,time.monotonic()+.5)
            while dual.prior.process.job_active(job)and time.monotonic()<drain:time.sleep(.01)
            require(code==0 and dual.prior.process.job_active(job)==0,"live exit/descendant cleanup")
    finally:
        try:
            if job is not None:dual.prior.transport.terminate_job(job)
        finally:
            if child is not None:
                if child.poll()is None:child.kill()
                child.wait(timeout=10)
                if child.stdin and not child.stdin.closed:child.stdin.close()
            dual.prior.transport.files_released([out,err])
    require(time.monotonic()<deadline and err.stat().st_size==0 and out.stat().st_size<=131072,
            "live final logs/deadline")
    if "qualification_manifest"in packet:
        validate_packet(packet)
    else:
        verify(packet["identity_path"]);dual.prior.files_ok(packet["controller_files"])
        dual.validate_command(packet["command"],packet["files"])
    return [json.loads(line)for line in out.read_text(encoding="utf-8").splitlines()]


def run(identity_path,directory,*,authorized=False):
    require(authorized is True,"explicit single reference diagnostic release required")
    require(sys.platform=="win32","Windows live controller")
    identity_path=Path(identity_path).resolve();directory=Path(directory).resolve()
    sources=qualified_sources();bound=verify(identity_path)
    require(not directory.exists(),"new owned campaign directory")
    deadline=time.monotonic()+75
    claim=claim_path(bound)
    with claim.open("x",encoding="utf-8")as f:
        f.write(json.dumps(dict(experiment_id=EXPERIMENT,seal_sha256=SEAL_SHA,
                               output=str(directory),controller_files=sources))+"\n")
    # No retries after this point,including directory/receipt/launch failure.
    directory.mkdir(exist_ok=False)
    receipt=dict(experiment_id=EXPERIMENT,seal_sha256=SEAL_SHA,plan_sha256=dual.PLAN_SHA,
                 claim=str(claim),controller_files=sources,worker_attempts=0,results=[],records=[],
                 diagnostic_complete=False,release_pending=False,decision="INVALID_RUN",reference_controls_qualified=False,
                 candidate_timing_allowed=False,performance_qualified=False,GPU_runs=0)
    specs=dual.plan()["workers"]
    try:
        persist(directory,receipt)
        for spec in specs:
            require(time.monotonic()<deadline and receipt["worker_attempts"]<4,"campaign release budget")
            worker_start=time.monotonic()
            bound=verify(identity_path);dual.prior.files_ok(sources)
            require(time.monotonic()<min(deadline,worker_start+15),"preworker identity deadline")
            command=command_for(bound,spec)
            packet=dict(identity_path=str(identity_path),seal_sha256=SEAL_SHA,plan_sha256=dual.PLAN_SHA,
                        controller_files=sources,command=command,
                        claim=str(claim),campaign_directory=str(directory),worker_directory=str(directory/spec["id"]),
                        files={f:digest(f)for f in[command[0],*command[3:]]})
            receipt["worker_attempts"]+=1;receipt["release_pending"]=True;persist(directory,receipt)
            rows=invoke(packet,directory/spec["id"],min(deadline,worker_start+15))
            receipt["records"].append(rows);receipt["release_pending"]=False;persist(directory,receipt)
            require(time.monotonic()<min(deadline,worker_start+15),"postworker cleanup deadline")
            verify(identity_path);dual.prior.files_ok(sources)
            result=dual.normalize(command,rows);receipt["results"].append(result)
            require(sum(r["max_encodes_consumed"]for r in receipt["results"])<=2080 and
                    sum(r["measured_seconds"]for r in receipt["results"])<=56,"campaign work/span budget")
            persist(directory,receipt)
            if result["decision"]!="DIAGNOSTIC_BLOCK_COMPLETE":
                receipt["decision"]=result["decision"];break
        else:
            require(time.monotonic()<deadline,"final campaign deadline")
            receipt["diagnostic_complete"]=True;receipt["decision"]="DIAGNOSTIC_COMPLETE_NOT_G2"
        return receipt
    except BaseException as error:
        receipt["decision"]="INVALID_RUN";receipt["failure"]=f"{type(error).__name__}: {error}";raise
    finally:
        receipt["release_pending"]=False
        receipt["cancelled_workers"]=[w["id"]for w in specs[receipt["worker_attempts"]:]]
        receipt["attempted_encode_ceiling"]=receipt["worker_attempts"]*520
        persist(directory,receipt)


def bootstrap(path):
    r=json.loads(Path(path).read_text(encoding="utf-8"))
    require(sys.stdin.buffer.readline().decode().strip()==r["nonce"],"live nonce fence")
    validate_packet(r)
    if "qualification_manifest"not in r:
        # Native release consumes a separate per-worker atomic claim as well.
        with (Path(r["worker_directory"])/"native-start.claim.private.json").open("x",encoding="utf-8")as f:
            f.write(json.dumps(dict(command=r["command"],seal_sha256=SEAL_SHA))+"\n")
    env=dict(os.environ,PATH=str(Path(os.environ["SystemRoot"])/"System32"))
    return subprocess.run(r["command"],stdin=subprocess.DEVNULL,env=env,
                          creationflags=subprocess.CREATE_NO_WINDOW).returncode


if __name__=="__main__":
    require(len(sys.argv)==3 and sys.argv[1]=="--child","closed live child entry")
    sys.exit(bootstrap(sys.argv[2]))
