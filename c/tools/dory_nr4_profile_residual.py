"""Exact residual88-case desktop correctness; no timing or installed admission."""

import json
from pathlib import Path
import sys
import time

try:
    from . import dory_nr4_desktop_boundary as boundary
    from . import dory_nr4_desktop_screen as transport
    from . import dory_nr4_desktop_stage_a as numerical
    from . import dory_nr4_g1_runner as runner
    from . import dory_nr4_g1_process as process
    from . import dory_nr4_g1_fixtures as fixtures
except ImportError:
    import dory_nr4_desktop_boundary as boundary
    import dory_nr4_desktop_screen as transport
    import dory_nr4_desktop_stage_a as numerical
    import dory_nr4_g1_runner as runner
    import dory_nr4_g1_process as process
    import dory_nr4_g1_fixtures as fixtures


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "docs/experiments/dory-native/nr4-profile-residual-plan.json"
PLAN_SHA = "b26fed10b8582e153345d2ed97e28bcca5a140e1d6e2bd4334b179431519fe62"


def load_plan():
    runner.require(runner.digest(PLAN) == PLAN_SHA, "profile plan identity")
    plan = json.loads(PLAN.read_text())
    runner.require(plan["generations"] == 22 and plan["maximum_total_attempts"] == 176 and
                   plan["maximum_generation_attempts"] == 8 and
                   plan["target_deadline_seconds"] == 20 and
                   plan["generation_deadline_seconds"] == 180, "profile budget scope")
    return plan


def completed(plan):
    seen = set()
    for name, expected in plan["prior_results_lf_sha256"].items():
        path = ROOT / name
        runner.require(fixtures.sha(path.read_bytes().replace(b"\r\n", b"\n")) == expected,
                       "profile prior result identity")
        result = json.loads(path.read_text())
        runner.require(result["passed"] is True, "profile prior result failed")
        ids = ({p["case_id"] for p in result["pairs"]} if "pairs" in result else
               {key for g in result["generations"] for key in g["case_ids"]})
        runner.require(not ids & seen, "profile overlapping prior cases")
        seen.update(ids)
    runner.require(len(seen) == 40, "profile prior forty-case scope")
    return seen


def commands(corpus, manifest, identity, directory, plan, seen):
    runner.require(identity["kind"] == "cuda_fixture_worker" and identity["device"] == 0 and
                   identity.get("desktop_screen_uuid") == transport.UUID and
                   identity.get("profile_residual_plan_sha256") == PLAN_SHA,
                   "profile worker identity")
    selected = sorted((c for c in manifest["cases"] if c["id"] not in seen),
                      key=lambda c: (c["width"], c["rows"], c["format"]))
    ids = [c["id"] for c in selected]
    order = (json.dumps(ids, separators=(",", ":")) + "\n").encode()
    runner.require(len(ids) == len(set(ids)) == 88 and fixtures.sha(order) ==
                   plan["case_order_sha256"], "profile exact residual/order")
    runner.require(plan["macro_orders_each_generation"] == [[0, 1], [1, 0], [0, 1], [1, 0]],
                   "profile balanced order")
    result = []
    for start in range(0, 88, 4):
        calls = []
        generation = start//4+1
        for index, case in enumerate(selected[start:start+4]):
            runner.require(case["cap_kind"] == "profile_budget_assumption" and
                           case["shared_cap"] == 101376 and case["width"] in plan["widths"] and
                           case["rows"] in plan["rows"] and case["format"] in (113, 114) and
                           case["outputs"] == (1, 7, 9)[case["rows"] % 3] and
                           case["output_bytes"] == case["rows"] * case["outputs"] * 4 and
                           0 < case["output_bytes"] <= 288, "profile geometry/output bound")
            expected = fixtures.dispatch(case["width"], case["rows"], case["shared_cap"])
            runner.require(expected is not None and expected == case["expected_dispatch"],
                           "profile launchable dispatch")
            for macro in plan["macro_orders_each_generation"][index]:
                mode = "reference" if macro == 0 else "candidate"
                output = Path(directory).resolve() / f"generation{generation}" / f"{len(calls):02d}" / "output.f32"
                argv = [str(Path(identity[mode]["path"]).resolve()), transport.SWITCH,
                        transport.UUID, "--case",
                        *[str(case[k]) for k in ("format", "width", "outputs", "rows",
                                                "row_words", "shared_cap")], "0",
                        str((Path(corpus) / case["files"]["weights.u32le"]["path"]).resolve()),
                        str((Path(corpus) / case["files"]["activations.f32le"]["path"]).resolve()),
                        str(output)]
                calls.append((case, mode, argv, output))
        runner.require(len(calls) == 8, "profile generation eight starts")
        result.append(calls)
    runner.require(len(result) == 22 and sum(c["output_bytes"] for c in selected) ==
                   plan["planned_compared_bytes"] == 9740, "profile campaign coverage")
    return result


def run(corpus, identity, directory, *, authorized=False):
    runner.require(authorized is True, "explicit profile-residual execution instruction required")
    runner.require(sys.platform == "win32", "Windows desktop diagnostic only")
    plan = load_plan()
    runner.require(identity["manifest_sha256"] == plan["manifest_sha256"], "profile manifest")
    seen = completed(plan)
    runner.check_identity(identity)
    manifest = runner.verified_corpus(corpus, identity)
    directory = Path(directory).resolve()
    prepared = commands(corpus, manifest, identity, directory, plan, seen)
    directory.mkdir(exist_ok=False)
    deadline = time.monotonic() + 4200
    receipt = dict(passed=False, scope="desktop-tolerant exact88regular-profile correctness",
                   authorization="Current user explicitly requests remaining88pairs in bounded identity-verified generations",
                   plan_sha256=PLAN_SHA, reused_case_ids=sorted(seen), starts=0, generations=[],
                   strict_admission_qualified=False, complete_device_G1=False,
                   performance_qualified=False, promotion=False)
    try:
        for g, calls in enumerate(prepared, 1):
            runner.require(time.monotonic() < deadline and
                           (g == 1 or receipt["generations"][-1]["passed"]),
                           "profile generation prerequisite")
            runner.check_identity(identity)
            (directory / f"generation{g}").mkdir()
            budget, buffers = transport.Budget(), {}
            result = dict(generation=g, passed=False, starts=0, calls=[], pairs=[])
            receipt["generations"].append(result)
            try:
                for case, mode, argv, output in calls:
                    runner.check_identity(identity)
                    runner.check_inputs(corpus, case)
                    raw, data = boundary.invoke(argv, output, case["output_bytes"], budget, deadline)
                    runner.check_identity(identity)
                    runner.check_inputs(corpus, case)
                    process.normalize(case, mode, identity, raw, data, 0, True)
                    result["calls"].append(dict(case_id=case["id"], mode=mode, native=raw,
                                                worker_sha256=identity[mode]["sha256"],
                                                output_sha256=runner.digest(output),
                                                output_classes=numerical.classify(data),
                                                input_sha256={k: v["sha256"] for k, v in case["files"].items()}))
                    buffers[(case["id"], mode)] = data
                    if all((case["id"], m) in buffers for m in ("reference", "candidate")):
                        comparison = runner.compare_buffers(buffers[(case["id"], "reference")],
                                                            buffers[(case["id"], "candidate")],
                                                            case["output_bytes"])
                        result["pairs"].append(dict(case_id=case["id"], **comparison))
                    result["starts"] = budget.starts
                    receipt["starts"] = sum(x["starts"] for x in receipt["generations"])
                    (directory / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
                runner.require(time.monotonic() < min(budget.deadline, deadline) and
                               budget.starts == 8 and len(result["pairs"]) == 4,
                               "profile generation coverage/deadline")
                result["passed"] = True
            finally:
                result["starts"] = budget.starts
                receipt["starts"] = sum(x["starts"] for x in receipt["generations"])
            runner.check_identity(identity)
        runner.require(receipt["starts"] == 176 and time.monotonic() < deadline,
                       "profile campaign coverage/deadline")
        receipt["passed"] = True
    except BaseException as error:
        receipt["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (directory / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
