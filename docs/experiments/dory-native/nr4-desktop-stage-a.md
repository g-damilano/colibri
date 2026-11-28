# EXP-NR4-DESKTOP-STAGE-A-001

## Authority and predetermined scope

The user explicitly selected **Authorize Stage A**, permitting implementation,
CPU guard tests, rebuild/linked-code verification and then only the eight-start
adverse correctness batch in`nr4-desktop-expansion-plan.json`.
Windows rendering is allowed; no timing, remaining corpus or installation is
authorized. The previous screen is reused, not repeated.

Exact order:004 macro0/1,083 macro1/0,031 macro0/1,068 macro1/0.
Both formats receive dedicated signed-zero and subnormal input coverage;
Q6 cases include2-byte row padding and halfword block starts; NR4 row tails
and partial output groups remain explicit. Planned190FP32/760bytes comparison.
Prediction is full-buffer finite bitwise equality, not a speedup.

## Narrow implementation

- `c/tests/dory_nr4_desktop_stage_a_worker.cu` is a separate entrypoint with
  only the four new shapes,99KiB cap, device0 and exact expected UUID plus
  sm120 checks. Old strict native main and first desktop worker are unchanged.
- `c/tools/dory_nr4_desktop_stage_a.py` binds the committed plan hash and
  original manifest/input identities, uses the unchanged Job transport,
  and raises the output ceiling to288bytes **only in this stage's planner**.
  The original180byte screen limit is not relaxed.
- Eight bootstrap attempts maximum, counting failures;20s/target,
  180s/generation; stop at first failure, no retries/reset/rebaseline.
  Existing Job start fence, log/output limits, owned-process cleanup and
  bounded owned-file-release checks are reused. These are not ETW fences or
  GPU-preemption guarantees. No unowned process is stopped.
- Both fresh executables must match original macro0/1 final kernel encodings
  and resources after independent re-extraction, before any launch.

CPU tests cover default deny before reads, sealed plan/case/order/input/
geometry drift,288byte shape, disjointness from completed fixtures, output
classes including signed zeros/subnormals and zero-norm cosine, first-pair
mismatch fail-stop with retained receipt. The actual native main text is
compiled against CPU-only CUDA stubs: all four admitted geometries, old
screen rejection, wrong switch/UUID/cap/device and valid-but-mismatched UUID.
Real Job/cleanup and unchanged strict-admission regressions are also run.
No test stub establishes device correctness or interval coverage.

## Numerical interpretation

Report observed output classes, without imposing fabricated nonzero counts.
Signed-zero inputs can legitimately produce positive-zero outputs; finite
subnormal inputs can underflow. Full bits, not float equality, decide parity.
For all-zero reference norms, cosine is undefined/null, not1. Macro0 is an
identical-backend control, not an independent mathematical oracle. Whole-buffer
top1 agreement is not a model-logit qualification.

## Actual result and revised explanation

**StageA passes:** eight successful targets, four complete finite buffers
bitwise equal;190 FP32 values/760bytes compared. Both rebuilt workers'
four kernel encodings/resources match original macro baselines. CPU suite:
**49 tests/55 subtests passed**. See`nr4-desktop-stage-a-tests.json` and
`nr4-desktop-stage-a-result.json` for source/artifact/raw-output identities.
Retained outputs/classifications replayed without new GPU starts.

| Case | Observed output classes per mode | Whole-buffer cosine |
|---|---|---|
| 004 Q5 signed zero | 45 positive zeros | undefined/null |
| 083 Q6 subnormal inputs | 14 subnormals,14 normals | 1 |
| 031 Q5 subnormal inputs | 72 normals | 1 |
| 068 Q6 signed zero | 45 positive zeros | undefined/null |

All pairs have zero absolute error/RMSE and exact buffer top1 parity.
The Q6 subnormal result is nontrivial: it includes actual nonzero subnormal
outputs, not only matching underflowed zeros. Q5 subnormal-input outputs are
nonzero normals; this is not evidence of Q5 subnormal **output** parity.
No negative-zero outputs occurred. Zero-input cases are valid bit comparisons
but do not prove negative-zero output preservation or broad arithmetic
correctness. Predicted equality was observed; no speedup prediction tested.

Together with the previous screen:8 distinct paired fixtures,16 targets,
301 compared FP32 values/1204bytes. Original manifest still has120 untested
pairs:116 launchable plus4 expected rejection pairs. Reuse all8 completed
case results where input/device/kernel identities match; do not re-run them
as a substitute for missing boundary/dispatch evidence.

No owned native process remained in the post-run process check. No unowned
process, Windows rendering or installed runtime was stopped/changed.
The StageA grant is consumed. Next useful numerical coverage includes the
remaining shared-cap/width/row-tail transitions and expected rejections;
StageB requires its own scope authorization and guard/identity review, not an
automatic30-generation campaign. Performance remains unmeasured.

This pass is only these four new pairs: no full128-case G1, all-model precision/
cache/API regression, strict admission, G2, latency/VRAM/ceiling, transfer
savings or promotion. Installed NO_CHANGE remains. Any additional generation
requires separately declared scope/authority; StageB is not auto-approved.
