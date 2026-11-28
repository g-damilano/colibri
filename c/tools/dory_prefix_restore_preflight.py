"""Disabled harness receipt verifier. No spawn, CUDA, device query or release."""
import json
from pathlib import Path
from tools import dory_tokenizer_baseline as base
from tools import dory_prefix_restore_launch_audit as launch

ROOT=base.ROOT
require=base.require
PLAN_SHA="a7d7712983d66d5a9974c056efafc694350b513094793290c5e615d6cf5ba076"
ROLES={"reference","candidate"}
SITES=set(launch.NAMES)
FAULTS={"preflight","hidden","K_span1","V_span1","K_span2","V_span2","submit","completion"}


def integer(value,minimum=0):
    return type(value)is int and value>=minimum


def paired_artifacts(packet):
    """Hash actual bytes, not a reported successful build or file basename."""
    require(set(packet)==ROLES,"both independent artifact roles")
    result={}
    for role,spec in packet.items():
        require(set(spec)=={"worker","backend","runtime","source_manifest"},"closed artifact schema")
        result[role]={}
        for kind,binding in spec.items():
            require(set(binding)=={"path","sha256"},"bound artifact fields")
            path=Path(binding["path"]).resolve()
            require(path.is_file()and base.digest(path)==binding["sha256"],"artifact bytes: "+role+"/"+kind)
            result[role][kind]=dict(path=str(path),sha256=binding["sha256"])
        require(spec["backend"]["sha256"]==launch.DLL_SHA,"unchanged qualified backend")
        require(spec["runtime"]["sha256"]==
                "47c6fc219d98fb4bd4e569ce56fb08795e28d89ec0ce1b44753ca0c072a6345c",
                "qualified paired CUDA runtime")
    require(result["reference"]["worker"]["sha256"]!=result["candidate"]["worker"]["sha256"],
            "distinct full/selective worker identities")
    require(result["reference"]["runtime"]["sha256"]==result["candidate"]["runtime"]["sha256"],
            "same runtime in paired workers")
    return result


def launch_log(events,nonce,artifacts):
    """Validate native-hook event semantics; does not establish hook provenance."""
    require(type(events)is list and 3<=len(events)<=4096,"bounded launch event list")
    initialized=set();seen={role:set()for role in ROLES};streams={};last=0
    for event in events:
        require(type(event)is dict and event.get("nonce")==nonce and
                integer(event.get("seq"),1)and event["seq"]==last+1,"nonce/contiguous event order")
        last=event["seq"];role=event.get("role")
        require(role in ROLES,"known paired role")
        if event.get("kind")=="init":
            require(role not in initialized and event.get("plan_sha256")==PLAN_SHA and
                    event.get("PDL")=="0"and event.get("fresh_selector_state")is True,
                    "fresh PDL0 initialization before launch")
            require(event.get("worker_sha256")==artifacts[role]["worker"]["sha256"]and
                    event.get("loaded_backend_sha256")==artifacts[role]["backend"]["sha256"]and
                    event.get("loaded_runtime_sha256")==artifacts[role]["runtime"]["sha256"],
                    "observed loaded pair identity")
            require(type(event.get("stream"))is str and event["stream"]not in("","0","legacy"),
                    "explicit nonlegacy stream identity")
            streams[role]=event["stream"];initialized.add(role)
        elif event.get("kind")=="launch":
            require(role in initialized and event.get("site")in SITES,"initialized known launch site")
            require(event.get("route")=="ordinary"and event.get("PDL_attribute")is False and
                    event.get("stream")==streams[role],"observed ordinary same-stream launch")
            seen[role].add(event["site"])
        else:raise ValueError("unknown launch event")
    require(initialized==ROLES and all(s==SITES for s in seen.values()),
            "complete ordinary-launch coverage for both roles")
    return dict(ordinary_sites={r:sorted(s)for r,s in seen.items()},events=len(events),
                native_hook_provenance_qualified=False)


def faults(rows):
    require(type(rows)is list and len(rows)==len(FAULTS),"all bounded fault seams")
    seen=set()
    for r in rows:
        point=r.get("point");require(point in FAULTS and point not in seen,"unique known injected seam")
        seen.add(point)
        require(r.get("injection")=="status_return_only"and
                r.get("actual_device_fault")is False,"no real device/driver fault injection")
        require(r.get("failure_observed")is True and r.get("published_success")is False and
                r.get("retried_failed_state")is False and r.get("read_failed_buffers")is False,
                "fault refusal,no fake parity/retry")
        if point=="preflight":
            require(r.get("enqueued_ops")==0,"preflight rejects before any mutation")
        else:
            require(r.get("checkpoint_valid")is False and r.get("device_failed")is True,
                    "partial/deferred failure quarantines state")
    return dict(injected_seams=len(seen),real_lost_device_cleanup_qualified=False)


def cleanup(r):
    require(r.get("private_job_membership_verified")is True and
            r.get("unowned_processes_touched")is False,"owned process boundary")
    require(type(r.get("active_job_processes"))is int and r["active_job_processes"]==0 and
            r.get("controller_handles_closed")is True and r.get("files_released")is True,
            "job/handle/file cleanup")
    require(r.get("buffer_release_status")=="checked_success"and
            r.get("completion_status")=="checked_success","checked CUDA completion/release,not void-free inference")
    return dict(receipt_shape_valid=True,actual_CUDA_release_provenance_qualified=False)


def device_admission(r,expected,first,last):
    require(r.get("kind")=="initialized_private_pair_lease"and
            r.get("device_uuid")==expected["device_uuid"]and
            r.get("pair_sha256")==expected["pair_sha256"]and
            r.get("owner_nonce")==expected["owner_nonce"],"lease bound to device/pair/owner")
    require(all(integer(x)for x in(first,last,r.get("start_tick"),r.get("end_tick")))and
            r["start_tick"]<=first<=last<=r["end_tick"]and
            r.get("clock_id")==expected["clock_id"],"one-clock full lease interval coverage")
    require(integer(r.get("initialized_payload_bytes"),1)and
            r["initialized_payload_bytes"]>=expected["required_initialized_payload_bytes"]and
            r.get("allocation_only")is False,"initialized payload admission,not empty allocation")
    require(r.get("foreign_owner_interference")is False and
            r.get("display_or_driver_mutation")is False,"preserve desktop/foreign owners")
    return dict(receipt_shape_valid=True,provider_provenance_qualified=False)


def audit_available(home):
    """Real present/missing evidence, without constructing a positive native receipt."""
    home=Path(home).resolve()
    require(base.digest(launch.PLAN)==PLAN_SHA,"unchanged disabled G1 plan")
    plan=json.loads(launch.PLAN.read_text(encoding="utf-8"));launch.validate_plan(plan)
    pins={
        "qualified_backend":(home/"dory-serial-packed-v1/coli_cuda.dll",launch.DLL_SHA),
        "offline_audit":(home/"dory-prefix-restore-launch-audit-v3/audit.private.json",
                         "70d14b605ab8e96a7645d344ac036c88ed218fba54f0451ad8a6df91d4b75b1b"),
    }
    available={}
    for name,(path,sha)in pins.items():
        require(path.is_file()and base.digest(path)==sha,"retained evidence identity: "+name)
        available[name]=dict(path=str(path),sha256=sha)
    offline=json.loads(pins["offline_audit"][0].read_text(encoding="utf-8"))
    require(offline["passed"]is True and offline["G1_selected"]is False and
            all(Path(f).is_file()and base.digest(f)==h for f,h in offline["files"].items()),
            "replayed offline-audit bindings,not receipt hash alone")
    # No trusted native evidence root exists yet. Self-reported JSON cannot create one.
    missing=["sealed_full_restore_worker_and_build",
             "sealed_selective_worker_and_build",
             "qualified_native_launch_hook_and_loaded_pair_receipt",
             "qualified_status_injection_seams",
             "checked_native_completion_release_and_owned_cleanup_receipt",
             "initialized_pair_device_lease_with_qualified_provider"]
    return dict(passed=True,scope="disabled CPU preflight/schema qualification only",
        plan_sha256=PLAN_SHA,available=available,missing_native_evidence=missing,
        decision="HOLD_BEFORE_NATIVE_START",live_release_available=False,
        native_harness_qualified=False,G1_selected=False,performance_qualified=False,
        fixture_receipts_can_release=False,native_runs=0,GPU_runs=0,timing_runs=0,serving_requests=0)


def record(home,directory):
    directory=Path(directory).resolve();require(not directory.exists(),"new preflight receipt directory")
    r=audit_available(home)
    sources=("c/tools/dory_prefix_restore_preflight.py","c/tests/test_dory_prefix_restore_preflight.py")
    r["files"]={str((ROOT/f).resolve()):base.digest(ROOT/f)for f in sources}
    r["files"][str(launch.PLAN.resolve())]=PLAN_SHA
    r["files"].update({e["path"]:e["sha256"]for e in r["available"].values()})
    offline=json.loads(Path(r["available"]["offline_audit"]["path"]).read_text(encoding="utf-8"))
    r["files"].update(offline["files"])
    directory.mkdir(exist_ok=False)
    (directory/"preflight.private.json").write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    require(all(base.digest(f)==h for f,h in r["files"].items()),"unchanged CPU preflight inputs")
    return r
