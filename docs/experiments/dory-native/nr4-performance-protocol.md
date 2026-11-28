# NR4 G2 proposal: CPU validated, not approved for timing

Baseline:`6f02655128bd065798593fa5091ced56fa1a2002`. E99/E100.
`c/tools/dory_nr4_performance_protocol.py::make_plan` binds the inventory and
complete128-case corpus receipt and generates a reproducible pre-outcome
schedule. Canonical sorted-key compact JSON plus LF SHA256:
`02ba012dd8d1ceaaaf242cc9a6472294b3e495f79dc034a4673418f0eca865a9`.
No CUDA import, launcher, benchmark binary or permission grant is included.
Runtime bounds below are specifications, not implemented watchdogs.

## Workload blocks

Inventory geometry, synthetic resident buffers; no model weights loaded.

| ID | Packed format | I × O | S | Runtime NR | Cache block |
|---|---|---|---|---|---|
| P0 | 113 | 2560 × 7168 | 4 | 4 | hot |
| P1 | 113 | 2560 × 4096 | 2 | 2 | rotating |
| P2 | 114 | 7168 × 2560 | 8 | 3 | rotating |
| P3 | 114 | 2560 × 1024 | 3 | 3 | hot |
| N0 | 113 | 2560 × 7168 | 1 | 1 | hot |
| N1 | 114 | 7168 × 2560 | 1 | 1 | rotating |
| H0 | 113 | 2560 × 7168 | 5 | 4 | rotating |
| H1 | 114 | 7168 × 2560 | 7 | 3 | hot |

113/114 mean Q5_K/Q6_K. N0/N1 are unchanged-code NR1 negative controls.
H0/H1 are held-out token geometries, not unseen checkpoint distributions.
P2/H1 exercise cap-reduced NR and row tails. Cache is a workload block,
not a crossed causal factor. Screen order:N1,P2,P0,P1,P3,N0.
H0,H1 require a complete valid promising screen.

## Measurement contract and bounds

Fresh paired modules in one owned worker/context per shape; independently
verify allocated code/resources, PE/modules, source/input hashes and actual
dispatch/device identity before timing. Require finite full-buffer bitwise
large-O parity and sentinel coverage: the earlier small-O corpus is insufficient.
Identical resident data, stream and rotation index reset at every batch.
RR labels must both execute actual reference code, not renamed candidate code.

Warmup32 launches/mode. Per shape:6RR-pre quartets,12RC quartets,6RR-post
quartets, independently shuffled equal ABBA/BAAB orientations at each stage.
Fixed256 eager launches per batch. Initialization/JIT/copies/allocation excluded.
Measure CUDA-event batch span/256 as resident eager-stream service time,
including contention and possible host submission gaps, **not pure kernel time**.
Host enqueue and synchronized wall spans use one monotonic CPU clock; never
subtract CPU/CUDA clocks. No graphs or profiling.

Rotating identical weight copies:ceil(2×queried L2/weight_bytes)+1, at most32,
working set strictly>2L2, total owned buffers≤256MiB. Unknown L2/excess fails.
Hot means repeated buffers, not exclusive cache residency.
At most8workers,40s/worker,360s/campaign,30s measured event spans,
197136 total launch calls including warmup/correctness. Batch spans must
be0.25–20ms; no adaptive iteration tuning after outcomes.
Future native TDR/containment safety must still be qualified.

No retries, discarded samples, resets or rebaseline. Artifact, correctness,
cleanup, deadline or noise failure cancels later work. No clock/power/driver/
display changes, unowned process termination or installed mutation.

## Inference and stopping

Quartet statistic:mean log(reference ms) minus mean log(candidate ms);
duration reduction=1-exp(-statistic). Outer/inner pairing cancels linear
log-time drift, not arbitrary interference.
RR maximum absolute reduction≤2%, median absolute reduction≤1%, pre/post
median batch drift≤5%. NR1 RC uses2% maximum/1% median limits.
Failure invalidates measurement, not candidate regression.

Every RC quartet must exceed max(3% reduction,2×maximum absolute RR reduction).
Also require one-sided exact balanced-label randomization p≤0.05/4 per primary
and≤0.05/2 per held-out shape. Enumerate all924 six-ABBA/six-BAAB assignments
using mean log ratio and orientation-independent raw quartet contrasts.
This assumes randomized exchangeable labels/no carryover; thermal/cache
carryover can violate it. It is not a confidence interval or exclusive-GPU
proof. Observed ranges are ranges, not uncertainty intervals.

After four complete RC quartets, all reductions≤-3% stops for futility,
not a qualified regression. Otherwise complete fixed12 quartets; no positive
early stop. Strong slower effects at completion are regressions; other valid
effects inconclusive. Both NR1 controls, all primaries and both held-outs
must pass conjunctively. Even then the analyzer returns a scoped signal
requiring live/artifact validation, never promotion.

## CPU result and causal update

From `c/`: `python -m pytest tests/test_dory_nr4_performance_protocol.py -q`

**11 passed,13 subtests passed in0.22s.**
Checks:deterministic inventory geometry versus existing dispatch model,
schedule balance/work caps, known-L2 allocation refusal, quartet sign,
924-label enumeration against independent enumeration, positive/slower/
inconclusive synthetic results, RR drift/NR1 invalidation, malformed/
nonfinite/partial records, effect floor, futility, held-outs and default denial.
Simulated gains are tests, not GPU observations.

Prediction:RR and unchanged NR1 stay within noise gates; if128→32 payload
casts materially help NR2–4, effects must clear controls. Registers remain80;
NO_CHANGE is plausible. CPU tests reduce decision-rule uncertainty without
GPU spend. No end-to-end latency/VRAM, hardware ceiling, full-model, transfer
savings, integration/default or convergence credit.

## Blocking policy decision

Desktop-coexistence measurement-policy approval remains **false**.
Strict physical-exclusion admission is unchanged. Noise controls do not
prove absence of foreign GPU work or causal purity. The user must approve
this declared scoped timing policy revision, or supply qualified isolated
measurement conditions. Prior correctness permission does not answer this.

If approved, implement and CPU-qualify paired-module identity, large-O parity,
recorder, budgets and native containment first; only then admit bounded timing.
Recipient campaigns remain deferred and G3–G5 are required before integration.
