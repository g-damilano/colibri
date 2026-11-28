# EXP-NR4-DISPATCH-BOUNDARY-PLAN-001

## Proposed next scope: two generations, at most16 starts

Reuse the eight completed paired fixtures; no rerun. Target two missing
one-byte dispatch boundaries symmetrically in Q5_K and Q6_K:

| Generation | Cases (NR4-G1 prefix) | Synthetic cap | Expected behavior |
|---|---|---|---|
| 1 | 056,120 | 2319 bytes | Reject: even NR1 needs2320 |
| 1 | 057,121 | 2320 bytes | Exact NR1 fit; eight single-row groups |
| 2 | 062,126 | 9279 bytes | NR4 does not fit; runtime NR3/template4, groups3/3/2 |
| 2 | 063,127 | 9280 bytes | Exact NR4 fit; groups4/4 |

Each case is a macro0/1 pair, in the balanced order sealed in
`nr4-dispatch-boundary-plan.json`. All have I512/O9/S8, mixed inputs.
Different caps within each format deliberately share identical input bytes:
cap is the factor, format a block; do not interpret workload variation as
the dispatch effect. Caps are **software policy budgets**, not measured
hardware-limit changes. No device setting is changed.

This proposal costs16 native targets maximum:4 expected rejected targets,
12 expected launch reports. Six numerical pairs compare432 FP32 values/
1728bytes; two status-only pairs require successful rejection. All numbers
are planning counts, not observations or timing predictions.

Why two generations instead of one: eight starts can cover both formats at
one boundary. Two preserve the existing eight-start cap while testing both
the rejection→NR1 boundary and NR3→NR4 fallback. A smaller asymmetric
four-pair selection would leave one format/boundary untested. The intermediate
NR1→NR2 and NR2→NR3 thresholds, width boundaries and remaining shapes stay
untested; do not label this full G1 or a complete factorial.

Prediction: exact listed dispatch/rejection in both modes, finite full-buffer
bitwise equality for launchable pairs, and no output on rejection.
NR1 is a negative control: its allocated code already matches across macros,
so no NR4-cache gain is predicted there. Runtime NR3 exercises the changed
NR4 template, including a final two-row group. No performance range is assigned.

## Authority and execution boundaries

**Not authorized or executed.** Request one explicit grant covering these
two declared generations only, at most16 bootstrap attempts counting failures.
Generation2 proceeds only if Generation1 passes with verified owned-process/
file cleanup and unchanged identities. This is planned sequential execution,
not a reset/rebaseline after failure or an automatic grant for another batch.

Desktop rendering is allowed. Installed Dory, Windows and every unowned
process remain untouched. No model weights, trace, mode/clock/power/driver
change, reset or performance measurements. Stop on first unexpected status,
bitwise mismatch, timeout, identity drift, malformed record or cleanup failure.
Keep the failure and cancel all remaining targets; no retry.

Proposed bounds:20s/target,180s/generation,420s overall native execution
campaign including inter-generation checks/finalization. CPU tests, build
and offline extraction precede that campaign. These diagnostic budgets do
not qualify or change the strict monitor's read/age/final-watermark contract.

Expected rejection means exit0, report0 launches and **no output file**;
an empty created output is not equivalent. Identity-only CUDA queries in
the new wrapper, if any, must be disclosed. Never infer no CUDA calls solely
from zero kernel launches. Rejected attempts count against start limits.

## Prerequisites before launches after approval

The existing desktop workers accept different shapes/caps; do not try these
commands against them. The shared desktop transport currently requires a
complete output file for every target. It cannot silently be reused unchanged
for rejection cases, or have its requirement globally weakened.

Implement a narrow stage-specific native guard and reviewed rejection-aware
transport path. Test wrong geometry/cap/UUID, expected no-output rejection,
unexpected rejection, unexpected output on rejection, malformed output,
first-generation failure blocking Generation2, exhaustion/global deadline
and permanent invalidation. Retain original screen/StageA artifacts and
strict admission behavior.

Rebuild macro0/1, independently extract all four relevant final kernel
encodings/resources per artifact against the original baselines (including
NR1 controls), then bind exact sources, executable, tool, manifest, plan and
input hashes. No launch before these identity checks pass. Host launch
records remain host metadata, not independently traced dispatch.

Record classifications/zero-norm cosine correctly; full finite bitwise
comparison stays the numerical gate. Paired control is the same isolated
backend, not an independent quantization oracle. Process cleanup does not
claim universal driver publication or exclusive interval coverage.

## Evidence, residual scope and requested decision

File-only verification binds the existing manifest and both prior result
hashes, checks selected input bytes, shape/caps/expected dispatch and balanced
order, disjointness from the eight completed pairs, and16-start/two-generation
arithmetic. No new GPU query or target is used.

Currently120 original corpus pairs remain:116 launchable/4 rejections.
If this proposal passes,112 remain:110 launchable/2 rejections.
Neither outcome is observed yet. Full-model/API/cache/default regression,
performance, hardware ceilings, convergence and measured transfer savings
remain unproved. Recipient campaigns and installed promotion remain deferred.

**Requested approval:** only this two-generation, at-most16-start
desktop-tolerant correctness proposal, including its prerequisite
implementation/CPU testing/rebuild/identity checks. It does not approve
the rest of StageB, timing, model loading or installation.
