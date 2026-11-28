"""Bounded two-generation desktop-tolerant dispatch/rejection diagnostic only."""

import json
from pathlib import Path
import secrets
import subprocess
import sys
import time

try:
    from . import dory_nr4_desktop_screen as transport
    from . import dory_nr4_desktop_stage_a as numerical
    from . import dory_nr4_g1_runner as runner
    from . import dory_nr4_g1_process as process
except ImportError:
    import dory_nr4_desktop_screen as transport
    import dory_nr4_desktop_stage_a as numerical
    import dory_nr4_g1_runner as runner
    import dory_nr4_g1_process as process


PLAN = Path(__file__).resolve().parents[2] / "docs/experiments/dory-native/nr4-dispatch-boundary-plan.json"
PLAN_SHA = "21634d7737f6790016b38ef94b9c3dcac65037bdbf096e4c9cb3c15415f61999"
CASES = (("NR4-G1-056", "NR4-G1-120", "NR4-G1-057", "NR4-G1-121"),
         ("NR4-G1-062", "NR4-G1-126", "NR4-G1-063", "NR4-G1-127"))


def load_plan():
    runner.require(runner.digest(PLAN) == PLAN_SHA, "boundary plan identity")
    plan = json.loads(PLAN.read_text())
    runner.require(tuple(tuple(c["case_id"] for c in g["cases"]) for g in plan["generations"]) ==
                   CASES and plan["maximum_total_start_attempts"] == 16, "boundary plan scope")
    return plan


def commands(corpus, manifest, identity, directory, generation, plan):
    runner.require(identity["kind"] == "cuda_fixture_worker" and identity["device"] == 0 and
                   identity.get("desktop_screen_uuid") == transport.UUID and
                   identity.get("desktop_boundary_plan_sha256") == PLAN_SHA, "boundary identity")
    runner.require(generation in (1, 2), "boundary generation scope")
    result = []
    for index, wanted in enumerate(plan["generations"][generation - 1]["cases"]):
        runner.require(wanted["case_id"] == CASES[generation - 1][index] and
                       wanted["macro_order"] == ([0, 1] if index % 2 == 0 else [1, 0]),
                       "boundary case/order scope")
        case = next(c for c in manifest["cases"] if c["id"] == wanted["case_id"])
        runner.require(all(case[k] == v for k, v in plan["geometry"].items()
                           if k != "output_bytes_when_launched") and case["output_bytes"] == 288 and
                       case["shared_cap"] == wanted["shared_cap"] and
                       case["format"] == wanted["format"], "boundary geometry/cap")
        runner.require(case["files"]["activations.f32le"]["sha256"] ==
                       plan["input_hashes"]["activations.f32le"] and
                       case["files"]["weights.u32le"]["sha256"] ==
                       plan["input_hashes"][f"weights_format{case['format']}"], "boundary inputs")
        expected = case["expected_dispatch"]
        if wanted["expected"] == "rejected":
            runner.require(expected is None, "boundary rejection prediction")
        else:
            runner.require(expected is not None and all(expected[k] == wanted[k] for k in
                           ("runtime_nr", "template_nr", "dynamic_shared_bytes", "live_rows")),
                           "boundary dispatch prediction")
        for macro in wanted["macro_order"]:
            mode = "reference" if macro == 0 else "candidate"
            output = Path(directory).resolve() / f"{len(result):02d}" / "output.f32"
            argv = [str(Path(identity[mode]["path"]).resolve()), transport.SWITCH, transport.UUID,
                    "--case", *[str(case[k]) for k in
                                ("format", "width", "outputs", "rows", "row_words", "shared_cap")],
                    "0", str((Path(corpus) / case["files"]["weights.u32le"]["path"]).resolve()),
                    str((Path(corpus) / case["files"]["activations.f32le"]["path"]).resolve()),
                    str(output)]
            result.append((case, mode, argv, output))
    runner.require(len(result) == 8, "boundary generation eight starts")
    return result


def invoke(argv, output, expected_bytes, budget, campaign_deadline):
    """Rejection-aware private Job path; does not weaken the original transport."""
    child = job = None
    clean = False
    try:
        runner.require(time.monotonic() < campaign_deadline, "boundary campaign expired")
        budget.reserve()
        output.parent.mkdir()
        nonce = secrets.token_hex(32)
        request = output.parent / "request.private.json"
        request.write_text(json.dumps(dict(command=argv, nonce=nonce,
                                          binary_sha256=runner.digest(argv[0]))))
        out, err = output.parent / "stdout.private", output.parent / "stderr.private"
        with out.open("xb") as stdout, err.open("xb") as stderr:
            try:
                child = subprocess.Popen([sys.executable, str(Path(transport.__file__).resolve()),
                                          "--child", str(request)], stdin=subprocess.PIPE,
                                         stdout=stdout, stderr=stderr, cwd=output.parent,
                                         creationflags=subprocess.CREATE_NO_WINDOW)
                job = process.assign_job(child.pid)
                runner.require(job is not None, "boundary Job assignment")
                runner.require(time.monotonic() < min(budget.deadline, campaign_deadline),
                               "boundary deadline before target release")
                child.stdin.write((nonce + "\n").encode())
                child.stdin.close()
                deadline = min(budget.deadline, campaign_deadline, time.monotonic() + 20)
                while True:
                    runner.require(out.stat().st_size <= 65536 and err.stat().st_size <= 65536,
                                   "boundary log bound")
                    runner.require(not output.exists() or
                                   (expected_bytes > 0 and output.stat().st_size <= expected_bytes),
                                   "boundary unexpected/oversized output")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("boundary target deadline")
                    try:
                        code = child.wait(timeout=min(.025, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        pass
                drain = min(campaign_deadline, time.monotonic() + .5)
                while process.job_active(job) and time.monotonic() < drain:
                    time.sleep(.01)
                runner.require(process.job_active(job) == 0 and code == 0,
                               "boundary exit/descendant cleanup")
            finally:
                try:
                    if job is not None:
                        transport.terminate_job(job)
                        clean = True
                finally:
                    if child is not None:
                        if child.poll() is None:
                            child.kill()
                        child.wait(timeout=10)
                        if child.stdin and not child.stdin.closed:
                            child.stdin.close()
        transport.files_released([out, err, output])
        runner.require(clean and out.stat().st_size <= 65536 and err.stat().st_size == 0,
                       "boundary cleanup/logs")
        if expected_bytes == 0:
            runner.require(not output.exists(), "boundary rejection wrote output")
            data = b""
        else:
            runner.require(output.is_file() and output.stat().st_size == expected_bytes,
                           "boundary complete output")
            data = output.read_bytes()
        runner.require(time.monotonic() < min(budget.deadline, campaign_deadline),
                       "boundary final deadline")
        return json.loads(out.read_text()), data
    except BaseException:
        budget.failed = True
        # This also verifies owned-file release when target/Job cleanup failed.
        transport.files_released([output.parent / "stdout.private",
                                  output.parent / "stderr.private", output])
        raise


def run(corpus, identity, directory, *, authorized=False):
    runner.require(authorized is True, "explicit boundary-plan authorization required")
    runner.require(sys.platform == "win32", "Windows boundary diagnostic only")
    plan = load_plan()
    runner.require(identity["manifest_sha256"] == plan["manifest_sha256"], "boundary manifest")
    runner.check_identity(identity)
    manifest = runner.verified_corpus(corpus, identity)
    directory = Path(directory).resolve()
    prepared = [commands(corpus, manifest, identity, directory / f"generation{g}", g, plan)
                for g in (1, 2)]
    directory.mkdir(exist_ok=False)
    deadline = time.monotonic() + 420
    receipt = dict(passed=False, scope="desktop-tolerant two-generation boundary correctness only",
                   authorization="User answered published scope prompt: Continues autonomously without asking.",
                   plan_sha256=PLAN_SHA, strict_admission_qualified=False, complete_device_G1=False,
                   performance_qualified=False, promotion=False, starts=0, generations=[])
    try:
        for g, calls in enumerate(prepared, 1):
            runner.require(time.monotonic() < deadline and
                           (g == 1 or receipt["generations"][-1]["passed"]),
                           "boundary generation prerequisite")
            runner.check_identity(identity)
            (directory / f"generation{g}").mkdir()
            budget, buffers = transport.Budget(), {}
            result = dict(generation=g, passed=False, starts=0, calls=[], pairs=[])
            receipt["generations"].append(result)
            try:
                for case, mode, argv, output in calls:
                    runner.check_identity(identity)
                    runner.check_inputs(corpus, case)
                    expected_bytes = case["output_bytes"] if case["expected_dispatch"] else 0
                    raw, data = invoke(argv, output, expected_bytes, budget, deadline)
                    runner.check_identity(identity)
                    runner.check_inputs(corpus, case)
                    process.normalize(case, mode, identity, raw, data, 0, True)
                    row = dict(case_id=case["id"], mode=mode, native=raw,
                               worker_sha256=identity[mode]["sha256"],
                               output_sha256=runner.digest(output) if expected_bytes else None,
                               output_absent=not output.exists(),
                               input_sha256={k: v["sha256"] for k, v in case["files"].items()})
                    if expected_bytes:
                        row["output_classes"] = numerical.classify(data)
                    result["calls"].append(row)
                    buffers[(case["id"], mode)] = data
                    if all((case["id"], m) in buffers for m in ("reference", "candidate")):
                        comparison = (runner.compare_buffers(buffers[(case["id"], "reference")],
                                                             buffers[(case["id"], "candidate")],
                                                             expected_bytes) if expected_bytes else
                                      dict(rejected_without_launch=True, output_absent=True))
                        result["pairs"].append(dict(case_id=case["id"], **comparison))
                    result["starts"] = budget.starts
                    receipt["starts"] = sum(x["starts"] for x in receipt["generations"])
                    (directory / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
                runner.require(time.monotonic() < min(budget.deadline, deadline) and
                               budget.starts == 8 and len(result["pairs"]) == 4,
                               "boundary generation coverage/deadline")
                result["passed"] = True
            finally:
                result["starts"] = budget.starts
                receipt["starts"] = sum(x["starts"] for x in receipt["generations"])
            runner.check_identity(identity)
        runner.require(receipt["starts"] == 16 and time.monotonic() < deadline,
                       "boundary campaign coverage/deadline")
        receipt["passed"] = True
    except BaseException as error:
        receipt["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (directory / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
