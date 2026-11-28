# EXP-NR4-DESKTOP-CORRECTNESS-001

## Explicit policy revision and scope

The user explicitly selected **Authorize correctness screen** in response to:
allow Windows desktop rendering during the eight-start NR4 correctness-only
screen, leave installed Dory untouched, and make no exclusive-GPU,
performance or promotion claim.

This is a new, desktop-tolerant diagnostic policy, **not** satisfaction of the
old all-foreign-attachment exclusion rule. Strict `admit_gpu`, monitor,
CPU admission and native strict-worker main remain unchanged. ETW coverage
is neither provided nor required for this separately authorized comparison.
Do not manufacture strict-admission receipts or whitelist desktop processes
in the existing monitor. General full-corpus/timing authority is not implied.

## Predetermined minimum discriminator

Hypothesis: the exact unscaled FP32-code cache in NR4 preserves complete
packed-float outputs at macro0/1 under the original synthetic fixtures.
Prediction: all four finite output buffers match bitwise; no measured speedup
prediction is made. Candidate was selected from existing offline evidence,
not from gaming-overlapped performance samples.

| Pair order | Fixture | Format / shape | Macro order |
|---|---|---|---|
| 1 | NR4-G1-009 | Q5_K I512 O9 S2 nr2 | 0,1 |
| 2 | NR4-G1-098 | Q6_K I4096 O1 S3 nr3 | 1,0 |
| 3 | NR4-G1-028 | Q5_K I2560 O9 S5 nr4+tail | 0,1 |
| 4 | NR4-G1-100 | Q6_K I4096 O9 S5 nr4+tail | 1,0 |

Eight fresh native targets, serialized in private kill-on-close Windows Jobs;
at most eight bootstrap start attempts, counting failures. Stop on first
invalid/mismatching pair; no retries, automatic resets or rebaseline.
Each target has a20s process budget; the generation has a180s deadline.
File/log limits are sampled, not hard disk quotas. No GPU reset or driver,
power/clock/display change. No desktop, gaming, serving or user process is
terminated. Only owned diagnostic Jobs are cleaned up.

`c/tests/dory_nr4_desktop_worker.cu` is a separate entrypoint that includes
the prepared device routine and retains the old HOLD main under another
name. It rejects all but the four fixed geometries,99KiB cap, device0 and an
explicit desktop diagnostic switch/expected UUID. Before launch it verifies
CUDA UUID and sm120 capability. Its routine checks device shared-memory
capacity, initializes output to NaNs, launches the original direct packed
float path, checks launch/synchronization, copies the complete output back,
rejects nonfinite values and checks cleanup errors.

`c/tools/dory_nr4_desktop_screen.py` separately binds fixture/artifact/source
hashes, checks linked code, assigns Jobs before target startup, checks
complete outputs and compares bitwise using the existing strict comparator.
Command bootstrap rechecks native executable hash. Cleanup checks Job
membership and bounded exclusive access to the owned output/log files;
that does not attest universal driver/ETW cleanup. Failure latches invalidate
the attempt. Process timeouts bound waiting, not an immediate GPU preemption
guarantee. The very small fixed launch scope is not a watchdog/TDR assurance.

Diagnostic binaries must be rebuilt and final kernel encodings independently
re-extracted against original macro0/1 compile evidence before any starts.
No model weights are loaded. Reference is macro0 of the identical isolated
backend, not an independent mathematical quantization oracle.
Host launch metadata is checked but is not independently traced dispatch.

## Evidence and interpretation

CPU regression scope includes the new explicit-authority/default-deny,
eight-start/deadline/latch, fixed balanced order/UUID tests; a real CPU-only
executable exercises the new Job/bootstrap and failure path. Existing strict
native-denial, parser, process and admission tests remain in the regression.

An initial build wrapper was accidentally given a1s background timeout and
was cancelled before any worker launch. A fresh build directory is used;
this is a procedural build failure, not a kernel regression.
CPU testing then exposed a Windows handle-release race on failure-path test
directory cleanup. The new diagnostic path now waits boundedly for exclusive
access to its owned files after Job cleanup, including failures; strict
production code was not modified. That rerun passed42 tests/38 subtests.
Additional CPU-stub compilation of the actual diagnostic main verifies all
four geometry guards and rejection before CUDA for wrong switch/UUID/shape/
cap/device. During a subsequent concurrent-build suite run, an existing CPU
descendant-PID absence assertion failed; a focused rerun passed7 tests/
6 subtests. Its cause is not established and it is not a GPU mismatch.

**Device screen passed:** eight successful targets, four complete finite
buffers equal bitwise,111 FP32 values/444 compared bytes. Absolute error/RMSE0,
whole-buffer cosine1 and top1 equal for each pair. Actual shared-memory limit
reported101376bytes, matching the fixture's99KiB budget. The allocation/
dispatch/device checks all passed. No owned native process remained in the
post-run process check. Retained raw outputs replay identically without new
GPU runs.

`nr4-desktop-screen-result.json` binds the result, private raw receipt and new
binary/dump identities. Final CPU suite:43 tests/42 subtests passed.
Independent extraction matches all four kernels per rebuilt macro mode
against original allocated-code evidence. Full source/input/artifact hashes
were checked before/after each target; strict admission sources are unchanged.

Prediction matched for this screen; there is no bitwise prediction error.
Confidence increases only for these tested Q5/Q6 nr2/3/4+tail cases. The
cache hypothesis survives; no change to the performance ranking is justified
without measurements. Next useful evidence is additional adverse/full-corpus
numerical coverage, subject to separate authorization. Do not rerun this
screen merely to generate another pass or count it as a full assurance round.

A pass means only these four desktop-tolerant paired cases passed. It is not full
device G1, all128 fixtures, independent math correctness, installed-model
qualification, G2, end-to-end latency, ceilings, transfer savings or promotion.
Full corpus and performance remain deferred until separately authorized and
qualified under a declared protocol. NO_CHANGE remains installed.
