"""Six bounded desktop-tolerant generations; unchanged rejection-aware transport."""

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
PLAN = ROOT / "docs/experiments/dory-native/nr4-remaining-boundaries-plan.json"
PLAN_SHA = "152dd7bc02f5e8dfa843a006aff2548309ab1e981a2a7adf3a08aa60393905dc"


def load_plan():
    runner.require(runner.digest(PLAN) == PLAN_SHA, "remaining-boundary plan identity")
    plan = json.loads(PLAN.read_text())
    runner.require(len(plan["generations"]) == 6 and plan["maximum_total_attempts"] == 48 and
                   plan["maximum_generation_attempts"] == 8 and
                   plan["target_deadline_seconds"] == 20 and
                   plan["generation_deadline_seconds"] == 180, "remaining-boundary budget scope")
    return plan


def completed(plan):
    seen = set()
    for name, expected in plan["prior_results_lf_sha256"].items():
        path = ROOT / name
        runner.require(fixtures.sha(path.read_bytes().replace(b"\r\n", b"\n")) == expected,
                       "prior result identity")
        result = json.loads(path.read_text())
        runner.require(result["passed"] is True, "prior result failed")
        ids = ({p["case_id"] for p in result["pairs"]} if "pairs" in result else
               {key for g in result["generations"] for key in g["case_ids"]})
        runner.require(not ids & seen, "overlapping prior evidence")
        seen.update(ids)
    runner.require(len(seen) == 16, "prior sixteen-case scope")
    return seen


def commands(corpus, manifest, identity, directory, plan, seen):
    runner.require([g["id"] for g in plan["generations"]] == list(range(1, 7)) and
                   plan["macro_orders_per_generation"] == [[0, 1], [1, 0], [0, 1], [1, 0]],
                   "remaining-boundary generation/order scope")
    runner.require(identity["kind"] == "cuda_fixture_worker" and identity["device"] == 0 and
                   identity.get("desktop_screen_uuid") == transport.UUID and
                   identity.get("remaining_boundaries_plan_sha256") == PLAN_SHA,
                   "remaining-boundary worker identity")
    result, selected = [], set()
    for generation in plan["generations"]:
        runner.require(len(generation["case_ids"]) == 4 and
                       len(generation["expected_runtime_nr"]) == 4, "four cases per generation")
        calls = []
        for index, key in enumerate(generation["case_ids"]):
            runner.require(key not in seen and key not in selected, "repeated completed/selected case")
            selected.add(key)
            case = next(c for c in manifest["cases"] if c["id"] == key)
            runner.require(case["outputs"] == 9 and case["rows"] == 8 and case["pattern"] == "mixed" and
                           case["output_bytes"] == 288 and case["format"] in (113, 114),
                           "remaining-boundary geometry")
            intermediate = case["width"] == 512 and case["shared_cap"] in (4639, 4640, 6959, 6960)
            width = case["shared_cap"] == 101376 and case["width"] in (
                5376, 5632, 7424, 7680, 11008, 11264, 22272, 22528)
            runner.require(intermediate or width, "remaining-boundary native scope")
            expected = fixtures.dispatch(case["width"], case["rows"], case["shared_cap"])
            runner.require(case["expected_dispatch"] == expected and
                           (expected["runtime_nr"] if expected else None) ==
                           generation["expected_runtime_nr"][index], "remaining-boundary dispatch")
            for macro in plan["macro_orders_per_generation"][index]:
                mode = "reference" if macro == 0 else "candidate"
                output = Path(directory).resolve() / f"generation{generation['id']}" / f"{len(calls):02d}" / "output.f32"
                argv = [str(Path(identity[mode]["path"]).resolve()), transport.SWITCH,
                        transport.UUID, "--case",
                        *[str(case[k]) for k in ("format", "width", "outputs", "rows",
                                                "row_words", "shared_cap")], "0",
                        str((Path(corpus) / case["files"]["weights.u32le"]["path"]).resolve()),
                        str((Path(corpus) / case["files"]["activations.f32le"]["path"]).resolve()),
                        str(output)]
                calls.append((case, mode, argv, output))
        runner.require(len(calls) == 8 and [c[1] for c in calls] ==
                       ["reference", "candidate", "candidate", "reference"] * 2,
                       "remaining-boundary balanced eight starts")
        result.append(calls)
    runner.require(len(selected) == 24 and len(result) == 6, "remaining-boundary campaign scope")
    return result


def run(corpus, identity, directory, *, authorized=False):
    runner.require(authorized is True, "explicit remaining-boundary execution instruction required")
    runner.require(sys.platform == "win32", "Windows desktop diagnostic only")
    plan = load_plan()
    runner.require(identity["manifest_sha256"] == plan["manifest_sha256"], "remaining-boundary manifest")
    seen = completed(plan)
    runner.check_identity(identity)
    manifest = runner.verified_corpus(corpus, identity)
    directory = Path(directory).resolve()
    prepared = commands(corpus, manifest, identity, directory, plan, seen)
    directory.mkdir(exist_ok=False)
    deadline = time.monotonic() + 1260
    receipt = dict(passed=False, scope="desktop-tolerant remaining intermediate-cap/width correctness",
                   authorization="Current user explicitly requested define and execute next bounded batch autonomously",
                   plan_sha256=PLAN_SHA, reused_case_ids=sorted(seen), starts=0, generations=[],
                   strict_admission_qualified=False, complete_device_G1=False,
                   performance_qualified=False, promotion=False)
    try:
        for g, calls in enumerate(prepared, 1):
            runner.require(time.monotonic() < deadline and
                           (g == 1 or receipt["generations"][-1]["passed"]),
                           "remaining-boundary generation prerequisite")
            runner.check_identity(identity)
            (directory / f"generation{g}").mkdir()
            budget, buffers = transport.Budget(), {}
            result = dict(generation=g, passed=False, starts=0, calls=[], pairs=[])
            receipt["generations"].append(result)
            try:
                for case, mode, argv, output in calls:
                    runner.check_identity(identity)
                    runner.check_inputs(corpus, case)
                    size = case["output_bytes"] if case["expected_dispatch"] else 0
                    raw, data = boundary.invoke(argv, output, size, budget, deadline)
                    runner.check_identity(identity)
                    runner.check_inputs(corpus, case)
                    process.normalize(case, mode, identity, raw, data, 0, True)
                    row = dict(case_id=case["id"], mode=mode, native=raw,
                               worker_sha256=identity[mode]["sha256"],
                               output_sha256=runner.digest(output) if size else None,
                               output_absent=not output.exists(),
                               input_sha256={k: v["sha256"] for k, v in case["files"].items()})
                    if size:
                        row["output_classes"] = numerical.classify(data)
                    result["calls"].append(row)
                    buffers[(case["id"], mode)] = data
                    if all((case["id"], m) in buffers for m in ("reference", "candidate")):
                        comparison = (runner.compare_buffers(buffers[(case["id"], "reference")],
                                                             buffers[(case["id"], "candidate")], size)
                                      if size else dict(rejected_without_launch=True, output_absent=True))
                        result["pairs"].append(dict(case_id=case["id"], **comparison))
                    result["starts"] = budget.starts
                    receipt["starts"] = sum(x["starts"] for x in receipt["generations"])
                    (directory / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
                runner.require(time.monotonic() < min(budget.deadline, deadline) and
                               budget.starts == 8 and len(result["pairs"]) == 4,
                               "remaining-boundary generation coverage/deadline")
                result["passed"] = True
            finally:
                result["starts"] = budget.starts
                receipt["starts"] = sum(x["starts"] for x in receipt["generations"])
            runner.check_identity(identity)
        runner.require(receipt["starts"] == 48 and time.monotonic() < deadline,
                       "remaining-boundary campaign coverage/deadline")
        receipt["passed"] = True
    except BaseException as error:
        receipt["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (directory / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
