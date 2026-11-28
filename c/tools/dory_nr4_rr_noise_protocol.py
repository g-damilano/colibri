"""CPU-only design/analysis for a new reference-only conditioning discriminator.

Not a launcher or admission provider. The failed G2 campaign remains closed.
"""

import hashlib
import json
import math
from pathlib import Path
import random
import statistics

try:
    from . import dory_nr4_performance_protocol as prior
except ImportError:
    import dory_nr4_performance_protocol as prior


ROOT = Path(__file__).resolve().parents[2]
SEED = 0xD04F103
FAILED_PATH = ROOT/"docs/experiments/dory-native/nr4-g2-desktop-result.json"
FAILED_SHA = "b7e2e3296df65ec9913ed4456645d6b3a95cbd1de0a7e5c94cfc90423a62afd2"
GATES = dict(rr_max_absolute_reduction=.02, rr_median_absolute_reduction=.01,
             early_late_median_drift=.05)


def canonical_sha(value):
    return hashlib.sha256((json.dumps(value, sort_keys=True, separators=(",", ":"))+"\n").encode()).hexdigest()


def make_plan():
    prior.require(prior.lf_digest(FAILED_PATH) == FAILED_SHA, "retained failed-run identity")
    failed = json.loads(FAILED_PATH.read_text())
    prior.require(failed["decision"] == "INVALID_NOISE" and
                  failed["timed_candidate_launches"] == 0, "reference-only failure prerequisite")
    rng = random.Random(SEED)
    conditions = ["short", "sustained"]
    rng.shuffle(conditions)
    order = [*conditions, *reversed(conditions)]
    workers = []
    for number, condition in enumerate(order, 1):
        schedule = []
        for epoch in ("early", "late"):
            for orientation in prior.orientations(rng, 6):
                schedule.append(dict(epoch=epoch, orientation=orientation, module="reference"))
        warmup = 64 if condition == "short" else 4096
        chunks = [min(256, warmup-j) for j in range(0, warmup, 256)]
        workers.append(dict(id=f"RR-{number}", condition=condition,
                            warmup_launches=warmup, warmup_chunks=chunks,
                            schedule=schedule, max_launch_calls=1+warmup+12*4*256))
    # Same shape/cache/inputs as N1; historical observations are not new samples.
    shape = {k: failed["shape"][k] for k in
             ("format", "width", "outputs", "rows", "runtime_nr", "template_nr",
              "dynamic_shared_bytes", "grid", "threads", "cache_block")}
    return dict(
        schema=1, experiment_id="EXP-NR4-RR-CONDITIONING-CPU-001",
        scope="CPU-only reference-only conditioning diagnostic proposal",
        failed_result_lf_sha256=FAILED_SHA, seed=SEED, shape=shape,
        reference_cubin_sha256=failed["selected_cubin_sha256"]["reference"],
        reference_input_manifest_sha256=failed["input_manifest_sha256"],
        reference_output_pair_sha256=failed["paired_output_sha256"],
        module_allowlist=["reference"], timed_candidate_launches=0,
        policy="Previously approved desktop coexistence;not physical exclusion",
        native_implementation_qualified=False, gpu_runs=0, launch_authorized=False,
        factor="Reference warmup64 versus4096 launches;all other workload settings fixed",
        workload_blocks="N1 synthetic rotating weights;early/late positions,adjacent worker pairs",
        worker_order=order, workers=workers, iterations_per_batch=256,
        max_workers=4, max_worker_seconds=40, max_campaign_seconds=180,
        max_launch_calls=sum(w["max_launch_calls"] for w in workers),
        max_measured_event_seconds=4*12*4*.020,
        max_warmup_event_seconds=sum(len(w["warmup_chunks"]) for w in workers)*.020,
        max_owned_allocation_bytes=256*1024*1024,
        max_copies=32, rotating_rule="Same known-L2 >2L2 rule as sealed G2;fixed rotation reset per batch",
        batch_ms_min=.25, batch_ms_max=20., warmup_chunk_ms_max=20., gates=dict(GATES),
        minimum_paired_median_noise_difference=.005,
        safety="Artifact/input/UUID/dispatch/correctness/cleanup/deadline/buffer/timer failure cancels later work;no retries",
        noise_endpoint="Retain all48predeclared reference quartets even if2% breached;mark condition failed permanently,never admit candidate",
        correctness="One finite full reference output per worker must match retained identity-matched N1 reference half bitwise;no new candidate load",
        host_metrics="Record enqueue and synchronized wall ms separately;no CPU/CUDA clock subtraction",
        inference="Two worker replicates/condition;descriptive contrasts only,no p-values/CI/causal thermal explanation",
        closure="Every outcome keeps candidate timing disabled;any conditioning signal needs a new independently predeclared validation",
        prohibitions=["No G2 retry/reset/rebaseline", "No threshold relaxation or discarded samples",
                      "No kernel recompile,weights loading,installed/driver/display mutation",
                      "No unowned process stop,trace or physical exclusion claim"])


def validate_plan(plan):
    # Do not permit caller-supplied factors or budgets to silently change the seal.
    prior.require(plan == make_plan(), "exact sealed reference-only design")
    return True


def analyze_worker(spec, record):
    """Analyze future already identity-checked records; noise is an endpoint."""
    try:
        prior.require(type(record) is dict and record["worker_id"] == spec["id"] and
                      record["condition"] == spec["condition"] and record["module"] == "reference" and
                      record["correctness_bitwise_equal"] is True and record["cleanup_ok"] is True,
                      "worker identity/correctness/cleanup")
        prior.require(type(record["worker_seconds"]) in (int, float) and
                      math.isfinite(record["worker_seconds"]) and 0 <= record["worker_seconds"] <= 40,
                      "worker deadline")
        warm = record["warmup"]
        prior.require(len(warm) == len(spec["warmup_chunks"]), "complete warmup chunks")
        for row, launches in zip(warm, spec["warmup_chunks"]):
            prior.require(row["module"] == "reference" and type(row["launches"]) is int and
                          row["launches"] == launches and type(row["event_ms"]) in (int,float) and
                          math.isfinite(row["event_ms"]) and 0 < row["event_ms"] <= 20.,
                          "warmup timing/count/module")
        rows = record["quartets"]
        prior.require(len(rows) == len(spec["schedule"]) == 12, "complete fixed reference sample")
        gains, epochs, totals = [], {"early": [], "late": []}, []
        for expected, row in zip(spec["schedule"], rows):
            prior.require(all(row[k] == v for k, v in expected.items()) and
                          type(row["iterations"]) is int and row["iterations"] == 256,
                          "quartet schedule/module identity")
            score = prior.quartet(row["orientation"], row["event_ms"])
            gains.append(prior.reduction(score))
            epochs[row["epoch"]].extend(row["event_ms"])
            totals.extend(row["event_ms"])
            for metric in ("enqueue_ms", "wall_ms"):
                prior.require(len(row[metric]) == 4 and all(type(x) in (int,float) and math.isfinite(x)
                              and x >= 0 for x in row[metric]), "finite host clock metric")
            prior.require(all(w >= e for w, e in zip(row["wall_ms"], row["enqueue_ms"])),
                          "synchronized wall precedes enqueue")
        launch_calls = 1+sum(w["launches"] for w in warm)+len(rows)*4*256
        prior.require(type(record["launch_calls"]) is int and
                      record["launch_calls"] == launch_calls == spec["max_launch_calls"],
                      "complete launch accounting")
        prior.require(type(record["timed_candidate_launches"]) is int and
                      record["timed_candidate_launches"] == 0, "candidate forbidden")
        maximum = max(map(abs, gains))
        median = statistics.median(map(abs, gains))
        drift = abs(statistics.median(epochs["late"])/statistics.median(epochs["early"])-1)
        violations = [i+1 for i, g in enumerate(gains) if abs(g) > GATES["rr_max_absolute_reduction"]]
        stable = not violations and median <= GATES["rr_median_absolute_reduction"] and \
            drift <= GATES["early_late_median_drift"]
        return dict(decision="STABLE_REFERENCE_BLOCK" if stable else "NOISY_REFERENCE_BLOCK",
                    worker_id=spec["id"], condition=spec["condition"],
                    max_absolute_reduction=maximum, median_absolute_reduction=median,
                    early_late_median_drift=drift, violating_quartets=violations,
                    signed_duration_reductions=gains, all_quartets_retained=len(rows),
                    launch_calls=launch_calls, measured_event_seconds=sum(totals)/1000,
                    warmup_event_seconds=sum(w["event_ms"] for w in warm)/1000,
                    candidate_timing_allowed=False, performance_qualified=False)
    except (ValueError, KeyError, TypeError, OverflowError) as error:
        return dict(decision="INVALID_RECORD_STOP", reason=str(error),
                    candidate_timing_allowed=False, performance_qualified=False)


def analyze_campaign(plan, records):
    """Hard failures block remaining records; noise never earns candidate admission."""
    try:
        validate_plan(plan)
        prior.require(type(records) is list and len(records) <= 4, "worker count")
        results = []
        for spec, record in zip(plan["workers"], records):
            result = analyze_worker(spec, record)
            results.append(result)
            if result["decision"] == "INVALID_RECORD_STOP":
                return dict(decision="INVALID_RECORD_STOP", workers=results,
                            later_workers_must_not_start=True, candidate_timing_allowed=False,
                            performance_qualified=False)
        if len(results) < 4:
            return dict(decision="INCOMPLETE_NO_REOPEN", workers=results,
                        candidate_timing_allowed=False, performance_qualified=False)
        by_condition = {c: [r for r in results if r["condition"] == c] for c in ("short", "sustained")}
        stable = {c: all(r["decision"] == "STABLE_REFERENCE_BLOCK" for r in rs)
                  for c, rs in by_condition.items()}
        differences = []
        for pair in (results[:2], results[2:]):
            matched = {r["condition"]: r for r in pair}
            differences.append(matched["short"]["median_absolute_reduction"] -
                               matched["sustained"]["median_absolute_reduction"])
        both_short_noisy = all(r["decision"] == "NOISY_REFERENCE_BLOCK" for r in by_condition["short"])
        if stable["sustained"] and both_short_noisy and all(d >= .005 for d in differences):
            decision = "CONDITIONING_SIGNAL_REQUIRES_FRESH_VALIDATION"
        elif all(stable.values()):
            decision = "BOTH_STABLE_NO_REOPEN"
        elif stable["short"] and not stable["sustained"]:
            decision = "SHORT_ONLY_STABLE_NO_CONDITIONING_BENEFIT"
        elif not any(stable.values()):
            decision = "NOISE_UNRESOLVED"
        else:
            decision = "INCONCLUSIVE_NO_REOPEN"
        return dict(decision=decision, workers=results, paired_median_noise_differences=differences,
                    launch_calls=sum(r["launch_calls"] for r in results),
                    measured_event_seconds=sum(r["measured_event_seconds"] for r in results),
                    warmup_event_seconds=sum(r["warmup_event_seconds"] for r in results),
                    candidate_timing_allowed=False, performance_qualified=False)
    except (ValueError, KeyError, TypeError, OverflowError) as error:
        return dict(decision="INVALID_RECORD_STOP", reason=str(error),
                    later_workers_must_not_start=True, candidate_timing_allowed=False,
                    performance_qualified=False)
