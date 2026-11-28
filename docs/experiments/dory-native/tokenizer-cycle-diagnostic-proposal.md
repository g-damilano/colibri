# EXP-CPU-TOKENIZE-CYCLES-DESIGN-001 — disabled independent diagnostic

Baseline: `f674eda77c2aca482148cd2589c05ea4ed971f7e`.
Requirements R1 preservation, R2 attribution, R3 falsifiable discrimination,
R4 independent controls, R6 deferred recipients, R9 incomplete closure.
Evidence E126/E127; M15.

**Proposal/offline CPU controller qualification passes. No native dual-counter
recorder exists yet; execution is disabled. Zero live measurements, candidate
timings, model/GPU runs or production changes. Not a G2 acceptance plan.**

## Distinct uncertainty and falsifiable prediction

The sole previous CPU campaign stopped at 7.497643% reference RR noise versus
2%. The cause remains unknown. Its raw records have QPC wall ticks, not owned
thread-cycle snapshots; retrospective scheduling attribution is impossible.
Correctness and the G0 operation counts do not fix that measurement failure.

New question H-WALL-CYCLE-DISSOCIATION: **does a new wall excursion co-occur
with changed raw cycle counts on the actual encoder thread?**

- An offending wall pair (>2%) with cycle change <=2% is a
  WALL_CYCLE_DISSOCIATION signature. It supports only the observed separation
  of channels, not scheduling as its cause.
- Same-sign wall and cycle excursions both >2% are CO_MOVING_EXCURSION:
  falsifies dissociation on that pair, but does not prove allocator/cache,
  frequency or intrinsic work as the cause.
- Opposed movement is OPPOSED_EXCURSION, requiring interpretation of counter
  semantics/instrumentation, not a benefit claim.
- No wall excursion in the bounded diagnostic is inconclusive about the old
  event; do not retry to obtain one. Missing/failed counters are invalid, not
  zero-cost or evidence for dissociation.

All wall failures still stop the diagnostic. Secondary data cannot compensate
for a failed wall gate or qualify candidate performance.

## Counter semantics and instrumentation contract

Use QPC wall time plus **QueryThreadCycleTime(GetCurrentThread())**, on the
owned native tokenizer worker thread only. No foreign-thread enumeration,
affinity/priority, clocks/power/driver/display change, extra threads or model
load. The tokenizer itself remains reference-only.

[Microsoft's API contract](https://learn.microsoft.com/en-us/windows/win32/api/realtimeapiset/nf-realtimeapiset-querythreadcycletime)
states that the counter includes user and kernel cycles and explicitly warns
**not to convert it to elapsed time**; CPU implementation/frequency behavior
varies. Therefore:

- Keep raw integer cycle endpoints/differences. No conversion to seconds,
  MHz, on-CPU duration, utilization or off-CPU time.
- Require successful API return, owned current-thread identity, bounded
  integer readings, monotonic endpoints and positive batch differences.
  Frequency variation/migration/counter semantics remain possible explanations,
  not controlled-away factors. This is not an independently calibrated
  substitute for QPC or scheduler trace.
- Bracket the start cycle query with QPC start_lo/start_hi, run the 64 encodes,
  then QPC end_lo/cycle query/end_hi. Wall span is end_lo-start_hi, in the same
  QPC clock. Cycle differences include query fringes and do not have exactly
  the same boundaries; preserve that limitation.
- Both query-bracket widths together must be <=0.1% of the wall span. QPC
  frequency must be positive, observed positive tick <=1us, and all readings
  monotonic. No cross-clock subtraction. A failed counter before encoding may
  report zero encodes and stop; partial work never becomes a valid batch.

The future native implementation must independently CPU-qualify API failure,
stuck/backward/wrapped readings, exact ownership, instrumentation boundaries,
complete IDs/guards, raw-output identity and Job cleanup with synthetic inputs.
No native timing release is enabled by the pure Python tests below.

## Fixed design and budgets

Canonical sorted compact JSON+LF from
`c/tools/dory_tokenizer_cycle_proposal.py::proposal()` SHA:
`113e94c205c4d57561e0816252697142b13430f5064f91aaf2117e8f36493ca6`.

- Four fresh reference workers maximum: **long,short,short,long**. Long is
  first because it held the observed failure, not because it is a new context
  chosen for better noise. Bind the original rendered bytes, complete
  1047/22-token vectors, 48-file preparation seal and isolated G1 receipt.
  Candidate selector must not be loaded/dispatched.
- Eight fixed warmup encodes and eight batches/worker, 64 encodes/batch.
  Four disjoint adjacent reference pairs, early/late epochs of two pairs
  each. Each epoch balances AB/BA label orders; alternate worker schedules
  are in the sealed plan. These labels are identical reference modules.
- **2080 maximum encodes**, four workers, 15s parent/worker, 14s native
  self-deadline, 75s campaign release/cleanup budget and <=56s measured spans.
  These are ceilings, not guarantees of completion or total CPU-time claims.
- Retain 0.25–2000ms batch bounds and numerical noise limits **2% maximum,
  1% median, 5% early/late drift**. Pair reduction is 1-B/A, with A/B assigned
  by fixed order; median uses absolute reductions. Drift uses wall batch
  medians across epochs. Secondary ratios are raw-cycle ratios only.
- Stop at the first failed batch/counter/ID/guard/clock/bracket/deadline,
  first failed pair maximum, or final median/drift/cleanup failure. Cancel
  later workers. Retain invalid data, including partial/zero work. No
  outlier removal, warmup search, retries, rebaseline or threshold relaxation.

**This is not the failed design repeated.** It adds a new observable, targets
a new falsifiable channel relationship, uses disjoint adjacent pairs rather
than RR quartets, and reduces the maximum encode budget from 8224 to2080.
It does not simply increase warmup or seek a passing sample.

The changed statistical unit is also why even a complete diagnostic with all
wall checks passing **cannot replace independently qualified G2 RR controls**.
Threshold values are not relaxed, but evidence scopes are not interchangeable.
If released later, this is a single reference-only causal diagnostic; no
candidate block follows automatically and no prior negative is erased.

## Offline CPU qualification

`dory_tokenizer_cycle_proposal.py` has **no subprocess, native counter call or
tokenizer execution path**. `release()` unconditionally refuses even explicit
authorization. `native_recorder_qualified=false`, `execution_enabled=false`,
`reference_controls_qualified=false` and `candidate_timing_allowed=false`
remain in the sealed plan. A perfect synthetic campaign cannot change them.

The offline replay validates counter/clock frames, fixed counts/order/epochs,
all gates and first-failure provenance. Campaign modeling cancels subsequent
workers on malformed identity/record, counter, noise, cleanup or deadline
failure. The future live wrapper still needs real Job/nonce qualification;
simulation does not prove a newly implemented wrapper safe.

From `c/`:

```
python -m pytest tests/test_dory_tokenizer_cycle_proposal.py tests/test_dory_tokenizer_selector_g1.py tests/test_dory_tokenizer_match_model.py tests/test_dory_tokenizer_baseline.py tests/test_dory_serving_boundary.py -q
39 passed, 122 subtests passed in 1.17s
```

New tests cover fixed plan/seal/budgets, permanent denial before any artifact
read, stable synthetic blocks remaining G2-unqualified, dissociated/co-moving/
opposed failures, counter errors before/after work, ID/guard failures,
zero/backward/wrapped/noninteger counters, excessive bracketing, timer/deadline
bounds, wrong thread/module/order, partial work, median/drift, records after a
first failure, first/middle/last worker cleanup failure, pre-release deadline
and missing historical cycles. There were no failed test runs or live trials
in this increment. Inherited G0/G1 checks replay retained artifacts, not timed
native candidates.

Retained historical replay result:

```
prior_wall_noise 0.07497643133049424
signature UNKNOWN_NO_THREAD_CYCLE_RECORDS
scheduling_cause_proven false
reference_controls_qualified false
```

The previous negative raw receipt and isolated G1 receipt hashes are unchanged.
No new performance directory or native recorder image was created.

## Decision and next minimum step

CPU qualification is **proposal/controller-model scope only**; actual counter
and native recorder/Job qualification remain undone. Next: implement and
CPU-qualify the reference-only dual-counter recorder against this seal,
without taking tokenizer timings. Then reassess whether releasing the single
diagnostic is still decision-relevant; it is not automatically queued here.

NO_CHANGE remains installed. G1 candidate correctness is retained, G2 deferred;
no integration/G3–G5, real-workload latency/VRAM gain, matched ceiling,
convergence or measured transfer saving is established. Transfer the
counter-unit/first-failure discipline conditionally, not CPU cycle semantics,
Dory thresholds as measured recipient effects or a scheduling diagnosis.
Recipient campaigns, GPU timing and upstream PR remain deferred.
