"""Separate reference-only diagnostic adapter. No implicit live execution."""

import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

try:
    from . import dory_nr4_rr_noise_protocol as protocol
    from . import dory_nr4_g1_runner as gates
    from . import dory_nr4_g1_process as process
    from . import dory_nr4_g1_linked as linked
    from . import dory_nr4_g2_assets as assets
    from . import dory_nr4_desktop_screen as transport
except ImportError:
    import dory_nr4_rr_noise_protocol as protocol
    import dory_nr4_g1_runner as gates
    import dory_nr4_g1_process as process
    import dory_nr4_g1_linked as linked
    import dory_nr4_g2_assets as assets
    import dory_nr4_desktop_screen as transport


PLAN_SHA = "d21a122ea6b1e585fa91bfba89fac7e5f610d3b1d7167a3cda22aab13efb97b1"
SWITCH = "--nr4-reference-noise-v1"
WN, XN, YN = 15052800, 28672, 10240


def sealed_plan():
    plan = protocol.make_plan()
    gates.require(protocol.canonical_sha(plan) == PLAN_SHA, "sealed RR plan")
    return plan


def check_files(files):
    gates.require(type(files) is dict and files and
                  all(Path(p).is_absolute() and gates.digest(p) == sha for p,sha in files.items()),
                  "RR file identity")


def verify(identity):
    plan = sealed_plan()
    gates.require(identity["kind"] == "nr4_rr_reference_worker" and
                  identity["plan_sha256"] == PLAN_SHA and identity["module_allowlist"] == ["reference"],
                  "RR reference-only identity/plan")
    gates.require(identity["policy"] == "approved_desktop_coexistence_no_exclusivity_claim" and
                  identity["authorization"] == "I approve that you continue working.",
                  "RR policy authority")
    check_files(identity["files"])
    files = identity["files"]
    required = [identity[k] for k in
                ("worker","cubin","sass","resources","assets_receipt","input_manifest","retained_pair",
                 "weights","activations")]
    required += list(identity["schedules"].values())
    required += [str((protocol.ROOT/n).resolve()) for n in
                 ("c/tests/dory_nr4_rr_worker.cpp","c/tests/dory_nr4_rr_contract.h",
                  "c/tools/dory_nr4_rr_runner.py","c/tools/dory_nr4_rr_noise_protocol.py")]
    gates.require(all(p in files for p in required), "RR required artifact/source binding")
    gates.require([p for p in files if Path(p).suffix == ".cubin"] == [identity["cubin"]] and
                  files[identity["cubin"]] == plan["reference_cubin_sha256"], "sole reference cubin")
    linked.pe_executable(identity["worker"])
    failed = json.loads(protocol.FAILED_PATH.read_text())
    gates.require(files[identity["assets_receipt"]] == failed["assets_receipt_sha256"] and
                  files[identity["input_manifest"]] == plan["reference_input_manifest_sha256"] and
                  files[identity["retained_pair"]] == plan["reference_output_pair_sha256"],
                  "RR retained evidence hashes")
    receipt = json.loads(Path(identity["assets_receipt"]).read_text())
    gates.require(receipt["passed"] and receipt["gpu_runs"] == 0, "RR offline assets passed")
    row = receipt["modes"][0]
    module = row["module"]
    gates.require(row["macro"] == 0 and module["sha256"] == files[identity["cubin"]] and
                  module["sass_sha256"] == files[identity["sass"]] and
                  module["resources_sha256"] == files[identity["resources"]], "RR reference dump binding")
    baseline_path = protocol.ROOT/"docs/experiments/dory-native/nr4-float-code-cache-compile-g0.json"
    gates.require(protocol.prior.lf_digest(baseline_path) == receipt["baseline_lf_sha256"],
                  "RR original code baseline")
    expected = json.loads(baseline_path.read_text())["comparison"]["modes"][0]["functions"]
    functions = assets.check_cubin_dumps(Path(identity["sass"]).read_text(),
                                        Path(identity["resources"]).read_text(), expected)
    gates.require(functions == module["functions"], "RR reference code/resources")
    manifest = json.loads(Path(identity["input_manifest"]).read_text())["N1"]
    for key, size in (("weights",WN),("activations",XN)):
        gates.require(files[identity[key]] == manifest[key]["sha256"] and
                      Path(identity[key]).stat().st_size == manifest[key]["bytes"] == size,
                      "RR N1 input length/hash")
    pair = Path(identity["retained_pair"]).read_bytes()
    gates.require(len(pair) == 2*YN, "RR retained pair length")
    gates.compare_buffers(pair[:YN], pair[YN:], YN)
    gates.require(set(identity["schedules"]) == {s["id"] for s in plan["workers"]}, "RR worker schedules")
    for spec in plan["workers"]:
        wanted = bytes(ord("0") if q["orientation"] == "ABBA" else ord("1") for q in spec["schedule"])
        gates.require(Path(identity["schedules"][spec["id"]]).read_bytes() == wanted, "RR sealed schedule")
    return plan


def prepare_identity(archive,worker,directory):
    """CPU-only identity preparation,reusing retained reference assets/inputs."""
    plan = sealed_plan()
    archive,directory = Path(archive).resolve(),Path(directory).resolve()
    worker = Path(worker).resolve()
    receipt_path = archive/"assets-v3/assets.private.json"
    failed = json.loads(protocol.FAILED_PATH.read_text())
    gates.require(gates.digest(receipt_path) == failed["assets_receipt_sha256"],
                  "RR preparation retained asset receipt")
    module = json.loads(receipt_path.read_text())["modes"][0]["module"]
    extracted = assets.extracted_files(receipt_path.parent/"extract0")
    gates.require(Path(module["path"]) in extracted, "RR preparation selected reference module")
    index = extracted.index(Path(module["path"]))
    sass = receipt_path.parent/f"mode0-file{index}-sass/stdout.private"
    resources = receipt_path.parent/f"mode0-file{index}-resources/stdout.private"
    manifest_path = archive/"inputs/inputs.private.json"
    gates.require(gates.digest(manifest_path) == plan["reference_input_manifest_sha256"],
                  "RR preparation retained inputs")
    manifest = json.loads(manifest_path.read_text())["N1"]
    # Refuse replacement of any earlier identity or attempt directory.
    directory.mkdir(exist_ok=False)
    schedules = {}
    for spec in plan["workers"]:
        path = directory/f"{spec['id']}-schedule.bin"
        path.write_bytes(bytes(ord("0") if q["orientation"] == "ABBA" else ord("1")
                               for q in spec["schedule"]))
        schedules[spec["id"]] = str(path)
    identity = dict(kind="nr4_rr_reference_worker",plan_sha256=PLAN_SHA,module_allowlist=["reference"],
                    policy="approved_desktop_coexistence_no_exclusivity_claim",
                    authorization="I approve that you continue working.",worker=str(worker),
                    cubin=module["path"],sass=str(sass),resources=str(resources),
                    assets_receipt=str(receipt_path),input_manifest=str(manifest_path),
                    retained_pair=str(archive/"run/N1/outputs.f32"),
                    weights=manifest["weights"]["path"],activations=manifest["activations"]["path"],
                    schedules=schedules)
    paths = [identity[k] for k in ("worker","cubin","sass","resources","assets_receipt",
                                   "input_manifest","retained_pair","weights","activations")]
    paths += list(schedules.values())
    paths += [str((protocol.ROOT/n).resolve()) for n in
              ("c/tests/dory_nr4_rr_worker.cpp","c/tests/dory_nr4_rr_contract.h",
               "c/tools/dory_nr4_rr_runner.py","c/tools/dory_nr4_rr_noise_protocol.py")]
    identity["files"] = {p:gates.digest(p) for p in paths}
    verify(identity)
    (directory/"identity.private.json").write_text(json.dumps(identity,indent=2)+"\n")
    return identity


def command_files(command):
    return [command[0], *command[4:9]]


def validate_command(command, files, reference_sha):
    plan = sealed_plan()
    gates.require(type(command) is list and len(command) == 10 and
                  all(type(x) is str for x in command) and command[1:3] == [SWITCH,transport.UUID] and
                  command[3] in {s["id"] for s in plan["workers"]}, "RR command scope")
    gates.require(set(command_files(command)) == set(files) and Path(command[0]).suffix == ".exe",
                  "RR command closed inputs")
    check_files(files)
    gates.require(reference_sha == plan["reference_cubin_sha256"] and
                  files[command[4]] == reference_sha, "RR command sole reference")
    gates.require(Path(command[9]).is_absolute() and not Path(command[9]).exists(), "RR fresh output")
    gates.require(all(Path(p).stat().st_size == n for p,n in
                  ((command[5],WN),(command[6],XN),(command[7],12),(command[8],2*YN))),
                  "RR input lengths")
    spec = next(s for s in plan["workers"] if s["id"] == command[3])
    wanted = bytes(ord("0") if q["orientation"] == "ABBA" else ord("1") for q in spec["schedule"])
    gates.require(Path(command[7]).read_bytes() == wanted, "RR command schedule")
    gates.require(files[command[8]] == plan["reference_output_pair_sha256"], "RR command retained output")


def invoke(command, directory, campaign_deadline):
    """Nonce before Job-contained release;no native release on expired budget."""
    files = {p:gates.digest(p) for p in command_files(command)}
    reference_sha = sealed_plan()["reference_cubin_sha256"]
    validate_command(command,files,reference_sha)
    gates.require(sys.platform == "win32" and time.monotonic() < campaign_deadline, "RR release deadline")
    directory = Path(directory).resolve()
    gates.require(Path(command[9]).resolve() == directory/"output.f32", "RR owned output directory")
    directory.mkdir(exist_ok=False)
    nonce = secrets.token_hex(32)
    request = directory/"request.private.json"
    request.write_text(json.dumps(dict(command=command,files=files,reference_sha=reference_sha,nonce=nonce)))
    out,err,output = directory/"stdout.private",directory/"stderr.private",Path(command[9])
    child = job = None
    start = time.monotonic()
    try:
        with out.open("xb") as stdout,err.open("xb") as stderr:
            child = subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"--child",str(request)],
                                     stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,cwd=directory,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
            job = process.assign_job(child.pid)
            gates.require(job is not None, "RR private Job assignment")
            deadline = min(campaign_deadline,start+40)
            gates.require(time.monotonic() < deadline, "RR deadline before nonce release")
            child.stdin.write((nonce+"\n").encode())
            child.stdin.close()
            while True:
                gates.require(out.stat().st_size <= 131072 and err.stat().st_size <= 65536,
                              "RR sampled log bound")
                gates.require(not output.exists() or output.stat().st_size <= YN, "RR sampled output bound")
                remaining = deadline-time.monotonic()
                gates.require(remaining > 0, "RR worker timeout")
                try:
                    code = child.wait(timeout=min(.025,remaining))
                    break
                except subprocess.TimeoutExpired:
                    pass
            drain = min(deadline,time.monotonic()+.5)
            while process.job_active(job) and time.monotonic() < drain:
                time.sleep(.01)
            gates.require(code == 0 and process.job_active(job) == 0, "RR exit/descendant cleanup")
    finally:
        try:
            if job is not None:
                transport.terminate_job(job)
        finally:
            if child is not None:
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=10)
                if child.stdin and not child.stdin.closed:
                    child.stdin.close()
            transport.files_released([out,err,output])
    gates.require(time.monotonic() < deadline and err.stat().st_size == 0 and
                  out.stat().st_size <= 131072 and output.is_file() and output.stat().st_size == YN,
                  "RR final logs/output/deadline")
    check_files(files)
    return [json.loads(line) for line in out.read_text().splitlines()],output.read_bytes(),time.monotonic()-start


def normalize(spec, rows, data, retained, worker_seconds):
    gates.require(type(rows) is list and len(rows) == 2+len(spec["warmup_chunks"])+12 and
                  rows[0]["kind"] == "identity" and rows[-1]["kind"] == "end", "RR record framing/count")
    header,footer = rows[0],rows[-1]
    expected = dict(worker_id=spec["id"],condition=spec["condition"],module="reference",module_count=1,
                    device=0,uuid=transport.UUID,cc=120,cap=101376,runtime_nr=1,template_nr=1,
                    shared=32272,grid=[320,1],threads=256,registers=46,local_bytes=0,
                    static_shared_bytes=0,binary_version=120,correctness_bitwise_equal=True,guard_unchanged=True)
    gates.require(all(header.get(k) == v for k,v in expected.items()), "RR loaded function/dispatch record")
    copies = protocol.prior.rotating_copies(header["l2_bytes"],WN,XN+2*YN)
    gates.require(header["copies"] == copies and header["owned_bytes"] == copies*WN+XN+2*YN,
                  "RR allocation record")
    gates.require(len(data) == YN and len(retained) == 2*YN, "RR complete reference output")
    comparison = gates.compare_buffers(data,retained[:YN],YN)
    warmup,quartets = [],[]
    n = len(spec["warmup_chunks"])
    for index,row in enumerate(rows[1:1+n],1):
        gates.require(row["kind"] == "warmup" and row["chunk"] == index, "RR warmup order")
        gates.require(all(type(row[k]) in (int,float) and math.isfinite(row[k]) and row[k] >= 0
                          for k in ("enqueue_ms","wall_ms")) and row["wall_ms"] >= row["enqueue_ms"],
                      "RR warmup host metrics")
        warmup.append(row)
    for row in rows[1+n:-1]:
        gates.require(row["kind"] == "quartet", "RR reference quartet only")
        quartets.append(row)
    record = dict(worker_id=spec["id"],condition=spec["condition"],module="reference",
                  correctness_bitwise_equal=True,cleanup_ok=True,worker_seconds=worker_seconds,
                  warmup=warmup,quartets=quartets,launch_calls=footer["launch_calls"],
                  timed_candidate_launches=footer["timed_candidate_launches"])
    result = protocol.analyze_worker(spec,record)
    gates.require(result["decision"] != "INVALID_RECORD_STOP", "RR invalid native record")
    gates.require(footer["module"] == "reference" and all(
        type(footer[k]) in (int,float) and math.isfinite(footer[k]) and
        abs(footer[k]-result[k]) < 1e-6 for k in ("measured_event_seconds","warmup_event_seconds")),
        "RR event-time accounting")
    return record,dict(result,comparison=comparison,output_sha256=hashlib.sha256(data).hexdigest())


def run(identity,directory,*,authorized=False):
    gates.require(authorized is True, "explicit separate RR diagnostic release required")
    gates.require(sys.platform == "win32", "Windows RR diagnostic")
    plan = verify(identity)
    directory = Path(directory).resolve()
    directory.mkdir(exist_ok=False)
    deadline = time.monotonic()+180
    retained = Path(identity["retained_pair"]).read_bytes()
    receipt = dict(passed=False,scope="reference-only diagnostic,not performance admission",
                   plan_sha256=PLAN_SHA,starts=0,workers=[],records=[],
                   candidate_timing_allowed=False,performance_qualified=False,promotion=False,
                   strict_admission_qualified=False)
    try:
        for spec in plan["workers"]:
            gates.require(time.monotonic() < deadline and receipt["starts"] < 4, "RR campaign bounds")
            verify(identity)
            target = directory/spec["id"]
            command = [identity["worker"],SWITCH,transport.UUID,spec["id"],identity["cubin"],
                       identity["weights"],identity["activations"],identity["schedules"][spec["id"]],
                       identity["retained_pair"],str(target/"output.f32")]
            receipt["starts"] += 1 # Includes failed attempts;no reset/retry.
            rows,data,seconds = invoke(command,target,deadline)
            verify(identity)
            record,result = normalize(spec,rows,data,retained,seconds)
            receipt["workers"].append(result)
            receipt["records"].append(record)
            gates.require(sum(r["launch_calls"] for r in receipt["workers"]) <= plan["max_launch_calls"] and
                          sum(r["measured_event_seconds"] for r in receipt["workers"]) <=
                          plan["max_measured_event_seconds"]+1e-9 and
                          sum(r["warmup_event_seconds"] for r in receipt["workers"]) <=
                          plan["max_warmup_event_seconds"]+1e-9, "RR cumulative work")
            (directory/"result.json").write_text(json.dumps(receipt,indent=2)+"\n")
        gates.require(time.monotonic() < deadline, "RR final campaign deadline")
        receipt["analysis"] = protocol.analyze_campaign(plan,receipt["records"])
        gates.require(receipt["analysis"]["decision"] != "INVALID_RECORD_STOP", "RR complete analysis")
        receipt["decision"] = receipt["analysis"]["decision"]
        receipt["passed"] = True # Procedural completeness only,not noise stability.
    except BaseException as error:
        receipt["decision"] = "INVALID_RECORD_STOP"
        receipt["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (directory/"result.json").write_text(json.dumps(receipt,indent=2)+"\n")
    return receipt


def bootstrap(path):
    config = json.loads(Path(path).read_text())
    gates.require(sys.stdin.buffer.readline().decode().strip() == config["nonce"], "RR nonce fence")
    validate_command(config["command"],config["files"],config["reference_sha"])
    environment = dict(os.environ,CUDA_MODULE_LOADING="EAGER",CUDA_CACHE_DISABLE="1",
                       PATH=str(Path(os.environ["SystemRoot"])/"System32"))
    return subprocess.run(config["command"],stdin=subprocess.DEVNULL,env=environment,
                          creationflags=subprocess.CREATE_NO_WINDOW).returncode


if __name__ == "__main__":
    gates.require(len(sys.argv) == 3 and sys.argv[1] == "--child", "RR helper entry")
    sys.exit(bootstrap(sys.argv[2]))
