# EXP-NR4-DESKTOP-EXPANSION-PLAN-001

## Next minimum discriminator — authorization requested

The completed four-pair screen is reused, not repeated. The next proposed
batch has **four new pairs/eight fresh targets**, desktop rendering allowed,
correctness only. No launch is authorized by this plan.

| Case | Format | I / O / S | Input / missing evidence | Macro order |
|---|---|---|---|---|
| 004 | Q5_K | 256 / 9 / 5 | Signed zero; NR4 tail1 and partial output group | 0,1 |
| 083 | Q6_K | 768 / 7 / 4 | Subnormal; three210-byte blocks, alternating word/halfword starts and2-byte row padding | 1,0 |
| 031 | Q5_K | 2560 / 9 / 8 | Subnormal; wider reduction/two full NR4 groups, diverse half scales | 0,1 |
| 068 | Q6_K | 256 / 9 / 5 | Signed zero; tail1,210-byte logical row padded to212 | 1,0 |

All IDs have the `NR4-G1-` prefix. Full manifest, exact shapes, expected
dispatch and input hashes are bound in`nr4-desktop-expansion-plan.json`.
Planned comparison is190 FP32 values/760 bytes. These are planned amounts,
not observed results.

The first screen covered finite-range/cancellation/mixed patterns, but not
dedicated signed-zero/subnormal cases. These cases test whether exact
unscaled code reuse remains bitwise neutral at those IEEE boundaries, rather
than spend another batch rechecking ordinary finite values.

Prediction: reference/candidate complete finite output buffers equal bitwise.
No speedup range or performance prediction is assigned. Both workers retain
`ftz=false`, original precision, reduction/grouping and scales. Macro0 is the
same isolated-backend control, not an independent mathematical oracle.

Signed-zero output may legitimately reduce to positive zero; do not invent
expected sign counts. For subnormal inputs, some products may legitimately
underflow. Report zero/nonzero/subnormal output counts to reveal trivial
coverage, but do not require arbitrary nonzero counts or change arithmetic
to manufacture them. Preserve exact bits; zero-norm cosine is undefined, not
1.0. Finite complete-buffer bitwise equality remains the focused acceptance
criterion and implies zero absolute error/RMSE and equal top1.

## Remaining numerical scope and staging

Original corpus:128 cases,124 launchable and4 expected dispatch rejections.
Completed:4 launchable pairs. Remaining: **124 pairs =120 launchable pairs
and4 rejection pairs**,248 targets, at least31 eight-start generations under
the existing per-generation cap.

StageA above consumes4 of the remaining launchable pairs. StageB would have
120 pairs/240 targets/30 generations, covering remaining S1–8, widths,
patterns, Q6 alignment, synthetic shared-cap nr4→3→2→1 transitions, width
boundaries and expected rejections. It is a separate proposal, not an
automatic continuation or authorization request bundled with StageA.
Do not label this fractional screen a full factorial or full-device G1.

An expected dispatch rejection must produce zero launches and no output;
whether a future diagnostic entrypoint performs identity-only CUDA queries
before rejection must be disclosed rather than called “no CUDA calls.”
Synthetic-cap tests are dispatch-policy cases, not device capacity limits.
Existing padding bytes are not a memory-sanitizer proof; this corpus does
not establish all out-of-bounds behavior or full-model cache semantics.

## Implementation prerequisites, not performed work

Current desktop worker deliberately accepts only the **old four shapes**;
current Python diagnostic caps output at180 bytes. StageA's031 buffer is288
bytes. Do not pass new fixtures to the old binary, bypass its guard, relabel
its identity, or silently loosen limits.

After explicit approval, add a stage-specific entrypoint/guard or reviewed
guard extension limited to these new shapes, update the exact plan and bound,
test native pre-CUDA rejection with CPU stubs and parent failure/cleanup,
then rebuild macro0/1 and independently re-extract kernel identities. Executable
identities will change; only scope-matched kernel encodings/fixture evidence
can be reused. Do not rerun the first screen merely because the host entrypoint
changed if the relevant code identities remain matched.

Preserve private Job startup containment, explicit CUDA UUID/device/capability
checks, identity/input seals, finite complete-buffer comparison and cleanup.
Keep20s/target and180s/generation watchdog budgets,8 bootstrap attempts counting
failures, sampled log/file bounds. Stop at first mismatch/error/timeout/drift/
cleanup failure. Preserve that failure and do not retry, reset or rebaseline.
No automatic new generation, boot, mode/clock/power change, user-process stop,
driver control, weights load, installed change or ETW capture.

Windows desktop coexistence is a declared policy choice, not an exclusive
physical-interval claim. Strict admission/monitor/native HOLD paths remain
unchanged. A pass earns only these four new paired comparisons. No G2,
installed/full-model correctness, promotion, ceilings or transfer-savings credit.

## Authority boundary and verification

The previous explicit grant was for one eight-start screen and is consumed.
This plan requires **a new grant for StageA only**. Broad GPU-use permission
is already acknowledged; no dedicated host or reboot is requested.
StageB/performance/recipient campaigns remain deferred.

CPU file-only validation checks: prior-result and manifest hashes, disjoint
completed/StageA sets, all selected input hashes/lengths, signed-zero/subnormal
bit coverage, Q6 padding and geometry/dispatch, remainder arithmetic and
zero-launch authorization flags. No new GPU query or worker was invoked.

**Requested decision:** authorize the eight-start StageA signed-zero/subnormal
correctness batch with Windows rendering allowed and installed Dory untouched,
or keep it planned/deferred. Approval would permit implementation/testing/
rebuild and then that batch only—not the full248-target remainder or performance.
