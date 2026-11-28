"""Single-use approved desktop-coexistence G2 screen. Strict admission unchanged."""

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
    from . import dory_nr4_performance_protocol as protocol
    from . import dory_nr4_g1_runner as runner
    from . import dory_nr4_g1_process as process
    from . import dory_nr4_g1_linked as linked
    from . import dory_nr4_g1_fixtures as fixtures
    from . import dory_nr4_desktop_screen as transport
    from . import dory_nr4_g2_assets as assets
except ImportError:
    import dory_nr4_performance_protocol as protocol
    import dory_nr4_g1_runner as runner
    import dory_nr4_g1_process as process
    import dory_nr4_g1_linked as linked
    import dory_nr4_g1_fixtures as fixtures
    import dory_nr4_desktop_screen as transport
    import dory_nr4_g2_assets as assets


PLAN_SHA = "02ba012dd8d1ceaaaf242cc9a6472294b3e495f79dc034a4673418f0eca865a9"
SWITCH = "--nr4-desktop-paired-v1"


def plan_digest(plan):
    return hashlib.sha256((json.dumps(plan, sort_keys=True, separators=(",", ":"))+"\n").encode()).hexdigest()


def verify(identity):
    runner.require(identity["kind"] == "nr4_g2_driver_worker" and
                   identity["plan_sha256"] == PLAN_SHA, "G2 identity/plan")
    runner.require(identity["policy"] == "approved_desktop_coexistence_no_exclusivity_claim" and
                   identity["authorization"] == "I approve that you continue working.",
                   "G2 explicit policy authority")
    runner.require(identity["files"] and all(Path(p).is_absolute() and runner.digest(p) == sha
                                          for p, sha in identity["files"].items()), "G2 file identities")
    runner.require(str(Path(identity["worker"]).resolve()) in identity["files"], "worker bound")
    linked.pe_executable(identity["worker"])
    receipt_path = identity["assets"]
    runner.require(receipt_path in identity["files"], "asset receipt bound")
    receipt = json.loads(Path(receipt_path).read_text())
    runner.require(receipt["passed"] and receipt["gpu_runs"] == 0 and
                   len(receipt["modes"]) == 2, "offline asset qualification")
    baseline = protocol.ROOT/"docs/experiments/dory-native/nr4-float-code-cache-compile-g0.json"
    runner.require(protocol.lf_digest(baseline) == receipt["baseline_lf_sha256"], "asset baseline")
    expected = json.loads(baseline.read_text())
    for mode, row in enumerate(receipt["modes"]):
        runner.require(row["macro"] == mode and
                       row["module"]["path"] in identity["files"] and
                       identity["files"][row["module"]["path"]] == row["module"]["sha256"],
                       "module identity/mode")
        selected = row["module"]
        runner.require(selected in row["equivalent_modules"], "selected module provenance")
        # Dump files, all equivalent modules and receipt are bound in identity.
        for module in row["equivalent_modules"]:
            runner.require(module["path"] in identity["files"] and
                           identity["files"][module["path"]] == module["sha256"], "all module copies")
            parent = Path(receipt_path).parent
            extracted = assets.extracted_files(parent/f"extract{mode}")
            runner.require(Path(module["path"]) in extracted, "module extraction path")
            index = extracted.index(Path(module["path"]))
            sass_path = parent/f"mode{mode}-file{index}-sass/stdout.private"
            runner.require(str(sass_path) in identity["files"] and
                           runner.digest(sass_path) == module["sass_sha256"], "SASS provenance")
            resources = parent/f"mode{mode}-file{index}-resources/stdout.private"
            runner.require(str(resources) in identity["files"] and
                           runner.digest(resources) == module["resources_sha256"], "resource provenance")
            functions = assets.check_cubin_dumps(sass_path.read_text(), resources.read_text(),
                expected["comparison"]["modes"][mode]["functions"])
            runner.require(functions == module["functions"], "kernel functions")
    return receipt


def prepare_inputs(directory):
    """New synthetic large-O G1 inputs, no device calls; never overwrite."""
    directory = Path(directory).resolve()
    directory.mkdir(exist_ok=False)
    plan = protocol.make_plan()
    runner.require(plan_digest(plan) == PLAN_SHA, "sealed performance plan")
    manifest = {}
    for spec in plan["shapes"]:
        case = dict(spec, pattern="finite_range")
        w, rw = fixtures.weights(case)
        x = fixtures.activations(case)
        runner.require(len(w) == spec["weight_bytes"], "inventory packed length")
        row = dict(row_words=rw)
        for key, data in (("weights", w), ("activations", x),
                          ("schedule", bytes(ord("0") if q["orientation"] == "ABBA" else ord("1")
                                             for q in spec["schedule"]))):
            path = directory/f"{spec['id']}-{key}.bin"
            path.write_bytes(data)
            row[key] = dict(path=str(path), sha256=runner.digest(path), bytes=len(data))
        manifest[spec["id"]] = row
    (directory/"inputs.private.json").write_text(json.dumps(manifest, indent=2)+"\n")
    return manifest


def validate_command(command, hashes):
    runner.require(len(command) == 10 and command[1:3] == [SWITCH, transport.UUID] and
                   command[3] in {s[0] for s in protocol.SPECS}, "native G2 command scope")
    inputs = [command[0], *command[4:9]]
    runner.require(set(inputs) == set(hashes) and all(Path(p).is_absolute() and runner.digest(p) == sha
                   for p, sha in hashes.items()) and Path(command[0]).suffix == ".exe",
                   "native G2 command inputs")
    runner.require(Path(command[9]).is_absolute() and not Path(command[9]).exists(),
                   "new absolute output")


def invoke(command, directory, deadline):
    """Fresh bootstrap in a private Job; 40s cap including initialization."""
    directory = Path(directory)
    directory.mkdir(exist_ok=False)
    hashes = {p: runner.digest(p) for p in [command[0], *command[4:9]]}
    validate_command(command, hashes)
    request = directory/"request.private.json"
    nonce = secrets.token_hex(32)
    request.write_text(json.dumps(dict(command=command, hashes=hashes, nonce=nonce)))
    out, err, output = directory/"stdout.private", directory/"stderr.private", Path(command[9])
    child = job = None
    spec = next(s for s in protocol.make_plan()["shapes"] if s["id"] == command[3])
    expected_bytes = 8*spec["rows"]*spec["outputs"]
    try:
        with out.open("xb") as stdout, err.open("xb") as stderr:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--child", str(request)],
                                     stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, cwd=directory,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
            job = process.assign_job(child.pid)
            runner.require(job is not None, "G2 private Job")
            runner.require(time.monotonic() < deadline, "G2 deadline before release")
            child.stdin.write((nonce+"\n").encode())
            child.stdin.close()
            end = min(deadline, time.monotonic()+40)
            while True:
                runner.require(out.stat().st_size <= 131072 and err.stat().st_size <= 65536,
                               "G2 log bound")
                runner.require(not output.exists() or output.stat().st_size <= expected_bytes,
                               "G2 output bound")
                remaining = end-time.monotonic()
                runner.require(remaining > 0, "G2 worker timeout")
                try:
                    code = child.wait(timeout=min(.025, remaining))
                    break
                except subprocess.TimeoutExpired:
                    pass
            drain = min(deadline, time.monotonic()+.5)
            while process.job_active(job) and time.monotonic() < drain:
                time.sleep(.01)
            runner.require(code == 0 and process.job_active(job) == 0, "G2 exit/cleanup")
    finally:
        if job is not None:
            transport.terminate_job(job)
        if child is not None:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=10)
            if child.stdin and not child.stdin.closed:
                child.stdin.close()
        transport.files_released([out, err, output])
    runner.require(err.stat().st_size == 0 and out.stat().st_size <= 131072 and
                   output.is_file() and output.stat().st_size == expected_bytes and
                   time.monotonic() < deadline, "G2 final logs/output/deadline")
    runner.require(all(runner.digest(p) == sha for p, sha in hashes.items()), "G2 inputs unchanged")
    return [json.loads(line) for line in out.read_text().splitlines()], output.read_bytes()


def normalize(spec, rows, data):
    runner.require(len(rows) >= 3 and rows[0]["kind"] == "identity" and rows[-1]["kind"] == "end",
                   "native G2 record framing")
    header, footer = rows[0], rows[-1]
    d = fixtures.dispatch(spec["width"], spec["rows"], 101376)
    runner.require(all(header.get(k) == v for k, v in dict(
        shape=spec["id"], device=0, cc=120, cap=101376, runtime_nr=spec["runtime_nr"],
        template_nr=spec["template_nr"], shared=d["dynamic_shared_bytes"],
        grid=[min((spec["outputs"]+7)//8, 1024), len(d["live_rows"])],
        threads=256, large_o_bitwise_equal=True).items()), "loaded dispatch/identity record")
    xn, yn = 4*spec["rows"]*spec["width"], 4*spec["rows"]*spec["outputs"]
    copies = (protocol.rotating_copies(header["l2_bytes"], spec["weight_bytes"], xn+2*yn)
              if spec["cache_block"] == "rotating_weights" else 1)
    runner.require(header["copies"] == copies and
                   header["owned_bytes"] == copies*spec["weight_bytes"]+xn+2*yn and
                   header["owned_bytes"] <= 256*1024*1024 and header["l2_bytes"] > 0,
                   "allocation/cache contract")
    comparison = runner.compare_buffers(data[:yn], data[yn:], yn)
    records, stop = [], None
    for row in rows[1:-1]:
        if row["kind"] == "quartet":
            runner.require(stop is None and len(records) < 24, "quartet after stop/extra")
            expected = spec["schedule"][len(records)]
            runner.require(all(row[k] == v for k, v in expected.items()) and row["iterations"] == 256,
                           "native schedule")
            protocol.quartet(row["orientation"], row["event_ms"])
            runner.require(all(len(row[k]) == 4 and all(type(x) in (int,float) and math.isfinite(x)
                           and x >= 0 for x in row[k]) for k in ("enqueue_ms", "wall_ms")),
                           "host metrics")
            records.append(row)
        else:
            runner.require(row["kind"] == "stop" and stop is None and row["decision"] in
                           ("INVALID_NOISE", "STOP_FUTILITY"), "stop record")
            stop = row["decision"]
    runner.require(footer["launch_calls"] == 66+len(records)*1024 and
                   footer["launch_calls"] <= 24642 and
                   math.isfinite(footer["event_seconds"]) and
                   abs(footer["event_seconds"]-sum(sum(r["event_ms"]) for r in records)/1000) < 1e-6,
                   "launch/event accounting")
    if stop == "INVALID_NOISE":
        runner.require(records and records[-1]["stage"] != "rc" and abs(protocol.reduction(
            protocol.quartet(records[-1]["orientation"], records[-1]["event_ms"]))) > .02,
            "noise stop provenance")
    elif stop == "STOP_FUTILITY":
        rc = [r for r in records if r["stage"] == "rc"]
        runner.require(len(records) == 10 and protocol.early_futility(
            [r["orientation"] for r in rc], [r["event_ms"] for r in rc]) == stop,
            "futility stop provenance")
    else:
        runner.require(len(records) == 24, "complete native record")
    result = dict(decision=stop, performance_qualified=False) if stop else protocol.analyze_shape(spec, records)
    return dict(**result, comparison=comparison, native=rows, launch_calls=footer["launch_calls"],
                event_seconds=footer["event_seconds"])


def run(identity, inputs, directory, *, authorized=False):
    runner.require(authorized is True, "explicit approved G2 policy required")
    runner.require(sys.platform == "win32", "Windows G2 worker")
    plan = protocol.make_plan()
    runner.require(plan_digest(plan) == PLAN_SHA, "sealed G2 plan")
    receipt_assets = verify(identity)
    # Validate every input/schedule before the first attempt.
    for spec in plan["shapes"]:
        row = inputs[spec["id"]]
        for key in ("weights","activations","schedule"):
            entry = row[key]
            runner.require(entry["path"] in identity["files"] and
                           identity["files"][entry["path"]] == entry["sha256"] and
                           Path(entry["path"]).stat().st_size == entry["bytes"], "G2 input manifest")
        expected = bytes(ord("0") if q["orientation"] == "ABBA" else ord("1") for q in spec["schedule"])
        runner.require(Path(row["schedule"]["path"]).read_bytes() == expected, "sealed native schedule")
    directory = Path(directory).resolve()
    directory.mkdir(exist_ok=False)
    deadline = time.monotonic()+360
    receipt = dict(passed=False, policy=identity["policy"], plan_sha256=PLAN_SHA,
                   strict_admission_qualified=False, performance_qualified=False, promotion=False,
                   starts=0, shapes={}, total_launch_calls=0, total_event_seconds=0)
    try:
        for key in plan["screening_order"]+plan["held_out_order"]:
            if key == plan["held_out_order"][0] and protocol.campaign_decision(
                    plan, receipt["shapes"], approved=True) != "HELD_OUT_INCOMPLETE_OR_NOT_CONFIRMED":
                receipt["decision"] = "NO_ADVANCE_TO_HELD_OUT"
                break
            runner.require(time.monotonic() < deadline and receipt["starts"] < 8, "G2 campaign bounds")
            verify(identity)
            spec = next(s for s in plan["shapes"] if s["id"] == key)
            target = directory/key
            row = inputs[key]
            command = [identity["worker"], SWITCH, transport.UUID, key,
                       *[m["module"]["path"] for m in receipt_assets["modes"]],
                       *[row[k]["path"] for k in ("weights","activations","schedule")],
                       str(target/"outputs.f32")]
            receipt["starts"] += 1  # failed attempts count, no reset
            native, data = invoke(command, target, deadline)
            verify(identity)
            result = normalize(spec, native, data)
            result["output_sha256"] = hashlib.sha256(data).hexdigest()
            receipt["shapes"][key] = result
            receipt["total_launch_calls"] += result["launch_calls"]
            receipt["total_event_seconds"] += result["event_seconds"]
            runner.require(receipt["total_launch_calls"] <= 197136 and
                           receipt["total_event_seconds"] <= 30, "G2 cumulative work")
            (directory/"result.json").write_text(json.dumps(receipt, indent=2)+"\n")
            wanted = "PASS_CONTROL" if spec["role"] == "negative_control" else "PROMISING"
            if result["decision"] != wanted:
                receipt["decision"] = result["decision"]
                break
        else:
            receipt["decision"] = protocol.campaign_decision(plan, receipt["shapes"], approved=True)
        receipt["passed"] = receipt["decision"] == "SCOPED_SIGNAL_REQUIRES_ARTIFACT_AND_LIVE_VALIDATION"
    except BaseException as error:
        receipt["failure"] = f"{type(error).__name__}: {error}"
        receipt["decision"] = "INVALID_RUN"
        raise
    finally:
        (directory/"result.json").write_text(json.dumps(receipt, indent=2)+"\n")
    return receipt


def bootstrap(path):
    config = json.loads(Path(path).read_text())
    runner.require(sys.stdin.buffer.readline().decode().strip() == config["nonce"], "G2 release fence")
    validate_command(config["command"], config["hashes"])
    environment = dict(os.environ, CUDA_MODULE_LOADING="EAGER", CUDA_CACHE_DISABLE="1",
                       PATH=str(Path(os.environ["SystemRoot"])/"System32"))
    return subprocess.run(config["command"], stdin=subprocess.DEVNULL, env=environment,
                          creationflags=subprocess.CREATE_NO_WINDOW).returncode


if __name__ == "__main__":
    runner.require(len(sys.argv) == 3 and sys.argv[1] == "--child", "G2 helper entry")
    sys.exit(bootstrap(sys.argv[2]))
