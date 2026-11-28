"""CPU-only G2 proposal, deterministic schedule and conservative decision rules.

No GPU imports, launcher, timing collection, permission grant or acceptance API.
"""

import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import statistics


ROOT = Path(__file__).resolve().parents[2]
SEED = 0xD04F2026
SPECS = (
    ("P0", "primary", "blk.1.ffn_gate.weight", 4, "hot"),
    ("P1", "primary", "blk.0.attn_q.weight", 2, "rotating_weights"),
    ("P2", "primary", "blk.1.ffn_down.weight", 8, "rotating_weights"),
    ("P3", "primary", "blk.0.attn_v.weight", 3, "hot"),
    ("N0", "negative_control", "blk.1.ffn_gate.weight", 1, "hot"),
    ("N1", "negative_control", "blk.1.ffn_down.weight", 1, "rotating_weights"),
    ("H0", "held_out", "blk.1.ffn_gate.weight", 5, "rotating_weights"),
    ("H1", "held_out", "blk.1.ffn_down.weight", 7, "hot"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lf_digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def orientations(rng, count):
    require(count % 2 == 0, "balanced quartet count")
    result = ["ABBA"] * (count//2) + ["BAAB"] * (count//2)
    rng.shuffle(result)
    return result


def rotating_copies(l2_bytes, weight_bytes, other_owned_bytes):
    require(all(type(x) is int for x in (l2_bytes, weight_bytes, other_owned_bytes)) and
            l2_bytes > 0 and weight_bytes > 0 and other_owned_bytes >= 0,
            "known positive cache/buffer sizes")
    copies = (2*l2_bytes+weight_bytes-1)//weight_bytes+1
    require(1 <= copies <= 32 and copies*weight_bytes+other_owned_bytes <= 256*1024*1024,
            "rotating working-set allocation bound")
    require(copies*weight_bytes > 2*l2_bytes, "rotating cache scope")
    return copies


def make_plan():
    inventory_path = ROOT / "docs/experiments/dory-native/inventory.json"
    coverage_path = ROOT / "docs/experiments/dory-native/nr4-corpus-coverage.json"
    inventory = json.loads(inventory_path.read_text())
    coverage = json.loads(coverage_path.read_text())
    require(coverage["passed"] and coverage["manifest_pairs"] == 128 and
            coverage["remaining_manifest_pairs"] == 0, "complete fixture corpus prerequisite")
    tensors = {t["name"]: t for t in inventory["tensors"]}
    rng, shapes = random.Random(SEED), []
    for key, role, symbol, rows, cache in SPECS:
        tensor = tensors[symbol]
        require(tensor["rank"] == 2 and tensor["type_name"] in ("Q5_K", "Q6_K"),
                "quantized matrix geometry")
        width, outputs = tensor["dims"]
        fmt = {"Q5_K": 113, "Q6_K": 114}[tensor["type_name"]]
        q = width//4
        nr = min(rows, 4)
        while nr > 1 and nr*(q+(q>>3)+1)*16 > 101376:
            nr -= 1
        require(nr*(q+(q>>3)+1)*16 <= 101376, "shape shared-memory feasibility")
        schedule = []
        for stage, count in (("rr_pre", 6), ("rc", 12), ("rr_post", 6)):
            for orientation in orientations(rng, count):
                schedule.append(dict(stage=stage, orientation=orientation))
        shapes.append(dict(id=key, role=role, tensor=symbol, format=fmt, width=width,
                           outputs=outputs, rows=rows, runtime_nr=nr,
                           template_nr=4 if nr > 1 else 1, cache_block=cache,
                           weight_bytes=tensor["nbytes"], schedule=schedule))
    primary = [s["id"] for s in shapes if s["role"] == "primary"]
    rng.shuffle(primary)
    negative = ["N0", "N1"]
    rng.shuffle(negative)
    held = ["H0", "H1"]
    rng.shuffle(held)
    return dict(
        schema=1, scope="CPU-only proposed desktop-coexistence performance qualification",
        measurement_policy_approved=False, gpu_timing_authorized=False, gpu_runs=0,
        seed=SEED, inventory_lf_sha256=lf_digest(inventory_path),
        corpus_coverage_lf_sha256=lf_digest(coverage_path),
        shapes=shapes, screening_order=[negative[0], *primary, negative[1]],
        held_out_order=held, held_out_requires_complete_valid_screen=True,
        quartets_per_contrast=12, launches_per_batch=256, warmup_launches_per_mode=32,
        max_native_workers=8, worker_deadline_seconds=40, campaign_deadline_seconds=360,
        max_total_launch_calls=197136, max_total_event_seconds=30,
        max_owned_allocation_bytes=256*1024*1024,
        rotating_rule="ceil(2*queried_L2_bytes/weight_bytes)+1 identical copies;1..32copies;working set strictly>2L2;total owned buffers<=256MiB;fail if unknown L2 orbound exceeded",
        timing_metric="Resident eager-stream CUDA-event batch span/256,including scheduling and possible host-submission gaps;not pure kernel duration",
        separate_host_metrics="enqueue and synchronized wall spans in one process-local monotonic clock;do not subtract CPU/CUDA clocks",
        correctness_before_each_shape="Fresh large-O buffers finite/full-buffer bitwise equal,sentinel coverage and matching actual dispatch;corpus O<=9 is not this proof",
        identity_before_timing="New paired modules in one owned worker/context with identical resident data/stream;independently verify PE/module/allocated code/resources/dispatch and source/input hashes",
        noise_gates=dict(batch_ms_min=.25, batch_ms_max=20., rr_max_absolute_reduction=.02,
                         rr_median_absolute_reduction=.01, rr_pre_post_median_drift=.05,
                         nr1_max_absolute_reduction=.02, nr1_median_absolute_reduction=.01),
        effect_floor=dict(minimum_duration_reduction=.03, rr_max_multiplier=2.),
        primary_family_alpha=.05/4, held_out_family_alpha=.05/2,
        randomization="Exact924 balanced6ABBA/6BAAB assignments;mean log ratio statistic;not independent-binomial p or a confidence interval",
        stopping="Any artifact/correctness/cleanup/deadline/noise failure invalidates scope and cancels later work;no discarded samples,retry,rebaseline or adaptive replication",
        early_futility="After4complete RC quartets,all duration reductions<=-3% =>STOP_FUTILITY,not a qualified regression;no promotion",
        acceptance="Both NR1 controls valid,all4primary and bothheldout PROMISING with fixed tests;only a scoped microbenchmark signal,not integration/default qualification",
        exclusions=["No clocks/power/driver/display changes", "No unowned process termination",
                    "No model weights/inference or installed changes", "No exclusive interval claim",
                    "No cache-mode causal contrast or whole-model Amdahl forecast"])


def quartet(orientation, times):
    require(orientation in ("ABBA", "BAAB") and len(times) == 4, "quartet structure")
    require(all(type(x) in (int, float) and math.isfinite(x) and .25 <= x <= 20
                for x in times), "batch timer bound/nonfinite")
    outer = (math.log(times[0])+math.log(times[3]))/2
    inner = (math.log(times[1])+math.log(times[2]))/2
    return outer-inner if orientation == "ABBA" else inner-outer


def reduction(score):
    return -math.expm1(-score)


def exact_p(orientations_, scores, *, slower=False):
    require(len(scores) == 12 and orientations_.count("ABBA") == 6 and
            orientations_.count("BAAB") == 6 and
            all(math.isfinite(x) for x in scores), "exact balanced randomization scope")
    raw = [score if orientation == "ABBA" else -score
           for orientation, score in zip(orientations_, scores)]
    sign = -1 if slower else 1
    observed = sign*statistics.mean(scores)
    extreme = 0
    total = 0
    for positions in itertools.combinations(range(12), 6):
        positive = set(positions)
        statistic = sign*sum(x if i in positive else -x for i, x in enumerate(raw))/12
        extreme += statistic >= observed-1e-12
        total += 1
    require(total == 924, "randomization enumeration")
    return extreme/total


def early_futility(orientations_, batches):
    require(len(orientations_) == len(batches) == 4, "four-quartet futility scope")
    gains = [reduction(quartet(o, b)) for o, b in zip(orientations_, batches)]
    return "STOP_FUTILITY" if all(g <= -.03 for g in gains) else "CONTINUE_FIXED_PLAN"


def analyze_shape(spec, records):
    """Analyze already identity-validated future data; never grants live admission."""
    try:
        require(spec["role"] in ("primary", "negative_control", "held_out"), "shape role")
        require(len(records) == len(spec["schedule"]) == 24, "complete fixed schedule")
        rr, rc, orientation, before, after = [], [], [], [], []
        for expected, row in zip(spec["schedule"], records):
            require(row["stage"] == expected["stage"] and
                    row["orientation"] == expected["orientation"] and
                    row["iterations"] == 256, "record/schedule/iteration identity")
            score = quartet(row["orientation"], row["event_ms"])
            if row["stage"] == "rc":
                rc.append(score)
                orientation.append(row["orientation"])
            else:
                rr.append(reduction(score))
                (before if row["stage"] == "rr_pre" else after).extend(row["event_ms"])
        require(len(rr) == len(rc) == 12, "contrast/control counts")
        rr_max, rr_median = max(map(abs, rr)), statistics.median(map(abs, rr))
        drift = abs(statistics.median(after)/statistics.median(before)-1)
        if rr_max > .02 or rr_median > .01 or drift > .05:
            return dict(decision="INVALID_NOISE", performance_qualified=False,
                        rr_max=rr_max, rr_median=rr_median, pre_post_drift=drift)
        gains = [reduction(x) for x in rc]
        if spec["role"] == "negative_control":
            decision = ("PASS_CONTROL" if max(map(abs, gains)) <= .02 and
                        statistics.median(map(abs, gains)) <= .01 else "INVALID_NR1_CONTROL")
            return dict(decision=decision, performance_qualified=False)
        floor = max(.03, 2*rr_max)
        p = exact_p(orientation, rc)
        p_slow = exact_p(orientation, rc, slower=True)
        alpha = .05/4 if spec["role"] == "primary" else .05/2
        decision = ("PROMISING" if min(gains) >= floor and p <= alpha else
                    "REGRESSION" if max(gains) <= -floor and p_slow <= alpha else "INCONCLUSIVE")
        return dict(decision=decision, performance_qualified=False, p_one_sided=p,
                    p_slower=p_slow, family_alpha=alpha, effect_floor=floor,
                    mean_log_ratio=statistics.mean(rc), observed_reduction_range=[min(gains), max(gains)],
                    reduction_from_mean_log_ratio=reduction(statistics.mean(rc)),
                    uncertainty_scope="Exact randomized-label p;observed range is not a confidence interval")
    except (ValueError, KeyError, TypeError, OverflowError) as error:
        return dict(decision="INVALID_RECORD", performance_qualified=False, reason=str(error))


def campaign_decision(plan, results, *, approved=False):
    if approved is not True:
        return "POLICY_APPROVAL_REQUIRED"
    controls = [s for s in plan["shapes"] if s["role"] == "negative_control"]
    if any(results.get(s["id"], {}).get("decision") != "PASS_CONTROL" for s in controls):
        return "INVALID_OR_INCOMPLETE_CONTROLS"
    primary = [s for s in plan["shapes"] if s["role"] == "primary"]
    if any(results.get(s["id"], {}).get("decision") != "PROMISING" for s in primary):
        return "NO_ADVANCE_TO_HELD_OUT"
    held = [s for s in plan["shapes"] if s["role"] == "held_out"]
    return ("SCOPED_SIGNAL_REQUIRES_ARTIFACT_AND_LIVE_VALIDATION" if
            all(results.get(s["id"], {}).get("decision") == "PROMISING" for s in held)
            else "HELD_OUT_INCOMPLETE_OR_NOT_CONFIRMED")
