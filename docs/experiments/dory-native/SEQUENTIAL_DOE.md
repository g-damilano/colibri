# Sequential experiment design

## Objective and experimental unit

Optimize verified throughput/TTFT/ITL/VRAM per total development and GPU cost,
not occupancy or instruction count alone. The experimental unit is one fresh
process running a pinned artifact, explicit startup selectors, deterministic
teacher-forced inputs, warmup, and one timed workload. Pair only runs with
identical workload and equivalent input/output semantics.

Evidence dataset: existing structured experiment JSONs under this directory,
linked by `OPTIMIZATION_LEDGER.md`; do not duplicate all raw observations in a
second database. `COORDINATION.md` is the single GPU queue and ownership map.
Raw logs, binaries, vectors and model files remain private.

## Factors versus workloads

| Kind | Variable | Levels/range | Feasibility |
|---|---|---|---|
| Algorithm factor A | Packed-word Q5_K/Q6_K decoder | original / candidate | Only specialized multirow path; serial decode does not activate it |
| Runtime factor B | Per-loop prefill batch capacity | initially 8 / 32; 16 reserved for augmentation/confirmation | Integer 1..128 supported; actual tail rows and resource dispatch must be recorded |
| Algorithm factor C | Exact grouped projections | independent / grouped | G1 pending; initially serial packed decode only; no grouping claim for multirow |
| Storage factor D | Packed weight arena | individual / arena | Already qualified memory improvement; no speed gain established, so fix off for initial kernel screening |
| Reuse factor E | Prefix reuse | off / on | Only repeated/extended prompt workloads; not a steady-state decode factor |
| Deferred factor | CUDA Graph replay | eager / graph | No admitted implementation; cannot include a nonexistent factor in a measured design |
| Workload block | Context/history | short 64 / long 1,025 initial, held-out 256 or window-boundary continuation | Context is not a tunable performance reduction |
| Workload block | Recurrence depth | fixed four initially; held-out one/two before qualification | Never skip loops to claim speedup |
| Workload block | Cache semantics | per_loop / last_loop | Distinct semantics, not optimization levels; last_loop remains serial |
| Workload block | Geometry/quantization/hardware | validated metadata and original checkpoint/RTX 5080 initially | Generalization requires later held-out compatible fixtures/models, not architecture aliases |

Do not fit an "interaction" between A and C in a workload where one is
inactive. Do not compare prefix hits against misses or arena capacity savings
against inference speed. Those are different responses/strata.

## Hard-to-change and split-plot handling

Kernel implementation/build is a hard-to-change factor; runtime batch and
selectors are subplot factors. Prefer one candidate DLL with original/candidate
startup selection so runtime comparisons share the same build. Keep a retained
DLL check to detect unintended default/codegen drift. Never confound candidate
with a newer compiler or changed host. Record compiler/host/backend/source
identities and model checksum.

If two candidate builds must differ, block by build and include same-build
off controls plus the common retained reference. Compilation and CPU-heavy
benchmarks may overlap research but not timed GPU screening: host interference
can otherwise confound a host-limited result.

## Current pilot and admission

Packed-word trial is a justified one-algorithm pilot: CPU checks already
compare 4,194,304 integer codes and 524,288 scale/min bits, and a default-off
backend permits a cheap same-build contrast. Parent runs minimal full-vector
G1 against retained/control/candidate, then two balanced pairs at **both**
64 and 1,025 prefill positions, fixed batch 8, depth four/per_loop.
It is not presented as a multi-factor design or sufficient final qualification.

The preceding half-shared trial decisively regressed prefill by 9.05%.
No augmentation is justified; the workstream is closed and patch archived.

## Next admitted augmentation, conditional on pilot value

If the packed pilot is promising or inconclusive at decision-relevant scale,
use the minimal full-rank four-run design for
`1, A, log2(B/8), A*log2(B/8)`:

| Cell | Packed A | Batch B | Coded A | Coded B |
|---|---:|---:|---:|---:|
| 1 | original | 8 | −1 | −1 |
| 2 | candidate | 8 | +1 | −1 |
| 3 | original | 32 | −1 | +1 |
| 4 | candidate | 32 | +1 | +1 |

Four corners are necessary to distinguish this two-factor interaction; a
fractional two-factor design aliases consequential effects. This is a
cost-justified four-cell screen, **not** an exhaustive grid over supported
batch sizes. Treat the log-batch response as a screening approximation, not a
promise of a smooth surface across dispatcher/resource boundaries.

Run within short/long workload blocks, using recorded seeded balanced
permutations, reverse/complement orders for the next replicate, paired original
controls, and no traces/event timing. Reuse pilot batch-8 observations only
when artifact/configuration identities and time-block drift controls justify
combining them; otherwise retain them as separate pilot evidence.

If A decisively fails, close A; evaluate B from existing applicable evidence
and a small current-build paired screen, not every A×B cell. If grouping C
passes G1, independently screen **decode continuation** at short/long primed
histories; A's prefill pilot does not qualify C.

## Resolve, refine, confirm

- **Resolve:** add only cells/replicates needed to separate an interaction
  that could change retention, or reduce noise that changes the decision.
  Report alias/model assumptions explicitly. Never pool depths/cache modes
  as noise replicates.
- **Refine:** test batch 16 as an interior point only if endpoint evidence
  suggests benefit or curvature. Add a response surface only within a stable
  kernel regime; use categorical dispatch otherwise. Bayesian optimization is
  not justified for four cheap cells; reserve it for a demonstrably costly
  mixed-factor space with a useful surrogate and uncertainty model.
- **Confirm:** fresh balanced baseline/best comparisons on held-out history
  256 or window boundary and held-out depth before expanded G3. Include
  continuation vectors/KV, not just final prefill top-1.
- **Integrate:** combine retained candidates incrementally at G4, measuring
  interference. Resource effects, launch changes and batching need not add.
- **Promote:** mandatory G5 numerical/API/cache/cancellation regression and
  publication audit; no promotion from a screening median.

Report pairs, uncertainty/dispersion, cold setup and actual active selector,
not only aggregate best throughput. Use elapsed/GPU cost to update priorities.
Do not increase repetitions to rescue a clearly inferior candidate.

## Pareto and closure

Current arena is retained for VRAM, not throughput. Larger prefill chunks
must also report TTFT/cancellation responsiveness and scratch. Device sampling
must first measure actual CPU sampler cost; argmax alone does not qualify
sampled tools/agent workloads.

Close individual hypotheses after decisive failures. Close an entire approach
after repeated failures unless a materially different reference-supported
mechanism appears. Global convergence remains **unproven** until dominant
avoidable work and residual hardware/comparable-implementation limits are
quantified; a long list of passing tests or failed local tweaks is not proof.
