"""Separately authorized four-pair adverse screen; reuses unchanged Job transport."""

import json
from pathlib import Path
import struct
import sys

try:
    from . import dory_nr4_desktop_screen as transport
    from . import dory_nr4_g1_runner as runner
    from . import dory_nr4_g1_process as process
except ImportError:
    import dory_nr4_desktop_screen as transport
    import dory_nr4_g1_runner as runner
    import dory_nr4_g1_process as process


CASES = ("NR4-G1-004", "NR4-G1-083", "NR4-G1-031", "NR4-G1-068")
PLAN = Path(__file__).resolve().parents[2] / "docs/experiments/dory-native/nr4-desktop-expansion-plan.json"
PLAN_SHA = "c3b852ebb7c887d0674baad1a3ceb3cca753d649aa666367961912bfb64db78b"


def load_plan():
    runner.require(runner.digest(PLAN) == PLAN_SHA, "Stage A plan identity")
    plan = json.loads(PLAN.read_text())
    runner.require(tuple(c["case_id"] for c in plan["stage_A"]["cases"]) == CASES and
                   plan["stage_A"]["maximum_worker_starts"] == 8, "Stage A scope")
    return plan


def classify(data):
    runner.require(len(data) > 0 and len(data) % 4 == 0, "classification length")
    counts = dict(positive_zero=0, negative_zero=0, subnormal=0, normal=0)
    for (word,) in struct.iter_unpack("<I", data):
        magnitude = word & 0x7fffffff
        runner.require(magnitude < 0x7f800000, "classification nonfinite")
        key = ("negative_zero" if word >> 31 else "positive_zero") if magnitude == 0 else (
            "subnormal" if magnitude < 0x00800000 else "normal")
        counts[key] += 1
    return counts


def commands(corpus, manifest, identity, directory, plan):
    runner.require(identity["kind"] == "cuda_fixture_worker" and identity["device"] == 0 and
                   identity.get("desktop_screen_uuid") == transport.UUID and
                   identity.get("desktop_stage_a_plan_sha256") == PLAN_SHA, "Stage A identity")
    result = []
    for index, wanted in enumerate(plan["stage_A"]["cases"]):
        runner.require(wanted["case_id"] in CASES, "Stage A case scope")
        runner.require(wanted["macro_order"] == ([0, 1] if index % 2 == 0 else [1, 0]),
                       "Stage A balanced macro order")
        case = next(c for c in manifest["cases"] if c["id"] == wanted["case_id"])
        for key in ("format", "width", "outputs", "rows", "pattern", "row_words", "output_bytes"):
            runner.require(case[key] == wanted[key], "Stage A fixture geometry/pattern")
        runner.require(case["expected_dispatch"] is not None and 0 < case["output_bytes"] <= 288 and
                       case["shared_cap"] == plan["stage_A"]["shared_cap_bytes"], "Stage A bounds")
        for kind, field in (("weights.u32le", "weights_sha256"),
                            ("activations.f32le", "activations_sha256")):
            runner.require(case["files"][kind]["sha256"] == wanted[field], "Stage A input identity")
        for macro in wanted["macro_order"]:
            mode = "reference" if macro == 0 else "candidate"
            output = Path(directory).resolve() / f"{len(result):02d}" / "output.f32"
            argv = [str(Path(identity[mode]["path"]).resolve()), transport.SWITCH,
                    transport.UUID, "--case",
                    *[str(case[k]) for k in ("format", "width", "outputs", "rows",
                                            "row_words", "shared_cap")], "0",
                    str((Path(corpus) / case["files"]["weights.u32le"]["path"]).resolve()),
                    str((Path(corpus) / case["files"]["activations.f32le"]["path"]).resolve()),
                    str(output)]
            result.append((case, mode, argv, output))
    runner.require(len(result) == 8 and tuple(dict.fromkeys(c[0]["id"] for c in result)) == CASES,
                   "Stage A four-pair scope")
    return result


def run(corpus, identity, directory, *, authorized=False):
    runner.require(authorized is True, "explicit Stage A authorization required")
    runner.require(sys.platform == "win32", "Stage A Windows diagnostic only")
    plan = load_plan()
    runner.require(identity["manifest_sha256"] == plan["manifest_sha256"], "Stage A manifest binding")
    runner.check_identity(identity)
    manifest = runner.verified_corpus(corpus, identity)
    directory = Path(directory).resolve()
    calls = commands(corpus, manifest, identity, directory, plan)
    directory.mkdir(exist_ok=False)
    budget, buffers = transport.Budget(), {}
    receipt = dict(passed=False, scope="desktop-tolerant Stage A adverse correctness only",
                   authorization="Explicit user selection: Authorize Stage A",
                   plan_sha256=PLAN_SHA, strict_admission_qualified=False,
                   complete_device_G1=False, performance_qualified=False, promotion=False,
                   starts=0, calls=[], pairs=[])
    try:
        for case, mode, argv, output in calls:
            runner.check_identity(identity)
            runner.check_inputs(corpus, case)
            raw, data = transport.invoke(argv, output, case["output_bytes"], budget)
            runner.check_identity(identity)
            runner.check_inputs(corpus, case)
            process.normalize(case, mode, identity, raw, data, 0, True)
            counts = classify(data)
            receipt["calls"].append(dict(case_id=case["id"], mode=mode,
                                        worker_sha256=identity[mode]["sha256"], native=raw,
                                        output_sha256=runner.digest(output), output_classes=counts,
                                        input_sha256={k: v["sha256"] for k, v in case["files"].items()}))
            buffers[(case["id"], mode)] = data
            if all((case["id"], m) in buffers for m in ("reference", "candidate")):
                comparison = runner.compare_buffers(buffers[(case["id"], "reference")],
                                                    buffers[(case["id"], "candidate")],
                                                    case["output_bytes"])
                receipt["pairs"].append(dict(case_id=case["id"], output_classes=counts, **comparison))
            receipt["starts"] = budget.starts
            (directory / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
        runner.require(budget.clock() < budget.deadline and budget.starts == 8 and
                       len(receipt["pairs"]) == 4, "Stage A coverage/deadline")
        receipt["passed"] = True
    except BaseException as error:
        budget.failed = True
        receipt["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        receipt["starts"] = budget.starts
        (directory / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
