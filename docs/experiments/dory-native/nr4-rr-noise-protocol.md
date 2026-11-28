# EXP-NR4-RR-CONDITIONING-CPU-001

## Outcome: new CPU-validated design, no GPU run

Baseline:`04734da133e206a9f1c77538a5f8f8d6ca5a9500`.
Requirement links:R1 preservation/authority,R2 qualified measurement,
R3 discriminating DoE,R4 identity,R6 deferred recipients,R9 incomplete closure.
E104/E105. No engine change, gain, integration or timing qualification.

`c/tools/dory_nr4_rr_noise_protocol.py::{make_plan,validate_plan,analyze_worker,
analyze_campaign}` defines a **different reference-only diagnostic**.
Canonical sorted-key compact JSON plus LF plan SHA256:
`d21a122ea6b1e585fa91bfba89fac7e5f610d3b1d7167a3cda22aab13efb97b1`.
No CUDA imports, launcher or native implementation. Current launch flag:false.

## Recovery and causal question

Retain failed `nr4-g2-desktop-result.json` unchanged, LF SHA256:
`b7e2e3296df65ec9913ed4456645d6b3a95cbd1de0a7e5c94cfc90423a62afd2`.
That screen remains INVALID_NOISE:fourth RRquartet4.025% apparent slowdown,
2%limit,zero candidate timed launches. Historical observations are **not**
additional samples in this new design. Do not repeat the old candidate screen,
select its favorable quartets, increase its threshold or fabricate a restart.

H-NOISE-CONDITIONING:longer bounded reference conditioning reduces reference
variation consistently across opposite worker orders. Alternative hypotheses:
time-local interference, cache/driver transients, host submission variability,
or no conditioning benefit. None is established by four historical quartets.
Warmup changes work/history;it does not identify GPU temperature or desktop
interference. No physical exclusion or telemetry claim.

## Minimum design and fixed workload

Single factor:64 versus4096 **reference** warmup launches. Short64 matches the
old total warmup count,not its two-module route:the new diagnostic loads only
the reference cubin. No historical-versus-new causal contrast is valid.
One shape/cache block:N1,Q6packed,I7168,O2560,S1,runtime/templateNR1,
shared32272,grid320×1,256threads. Reuse hash-matched synthetic inputs,reference
cubin/code/resources and retained N1reference output. No candidate module or
model weights. Preserve original128case corpus;no corpus rerun.

Four fresh workers:short,sustained,sustained,short (seeded before observations).
Adjacent pairs contain both conditions in opposite orders;mirrored order
balances affine worker-position drift,not nonlinear drift/carryover. Fresh
contexts do not reset physical thermal/cache state. Two runs/condition are
**descriptive replication only**;no p-values,confidence intervals,independence
assumption or causal thermal inference.

Each worker:

1. Bind UUID/sm120/cap,source/tool/PE/module/input hashes and actual function
   resources/dispatch. Reference-only allowlist;candidate path/launch forbidden.
2. Produce one complete finite reference output from NaN sentinels and compare
   bitwise with the first half of the hash-bound retained N1paired output.
   This reuses identity-matched evidence,not an independent arithmetic oracle.
3. Fixed warmup64 or4096,split into chunks≤256. Synchronize at chunk boundaries;
   retain every warmup count/event span. No adaptive stabilization until lucky.
4. Twelve reference/reference quartets,256launches/batch. First6early/last6late,
   each epoch3ABBA/3BAAB in seeded shuffled order. Labels always execute
   **the same reference function**,same output address/inputs/rotation sequence.
5. Retain CUDA-event eager-service spans plus separate CPU enqueue and
   synchronized wall spans. No cross-clock subtraction or pure-kernel claim.

Rotating identical copies still strictly exceed2×known L2,≤32copies and
≤256MiB owned buffers. Same fixed batch-start rotation reset as prior test.
Cache is fixed workload context,not a second factor or observed cause.

## Budgets, safety and distinction from performance admission

At most4workers,40s/worker,180s/campaign.
Exactly57476maximum launch calls:49152timed+8320warmup+4correctness.
Timed batch event spans0.25–20ms;warmup chunk spans>0–20ms.
Upper event-span sums:3.84s measured+0.68s warmup=4.52s.
This is not total GPU/campaign cost;initialization/copies/correctness/context
and host stalls remain additional work. Abort on wall/work/allocation limits.

**Safety/identity/correctness/cleanup/nonfinite/out-of-bound timer failures
cancel all later work.** Failed attempts count,no retries,no unowned process
termination,no clock/power/driver/display/installed changes,no tracing.
Existing native G2worker retains its original first-noise stop unchanged.

For this **proposed diagnostic only**,noise is the predeclared response:
retain all48quartets even after a2%violation,while permanently marking the
affected block failed. This is an explicit new data-collection rule,not
permission to continue candidate measurement or score away a failed gate.
It must be wired and CPU-qualified in a separate reference-only native worker
before live use;the current proposal/analyzer cannot launch anything.

Fixed gates retained:maximum absolute RRreduction≤2%,median absolute
RRreduction≤1%,early/late median batch drift≤5%. Quartet statistic and
duration-reduction formula are reused unchanged. No discarded samples,
threshold search,rebaseline or adaptive replication.

## Predeclared descriptive decisions

- Both sustained blocks pass,**both** short blocks fail,and short-minus-
  sustained median absolute noise≥0.5percentage point in **each** adjacent
  pair:CONDITIONING_SIGNAL_REQUIRES_FRESH_VALIDATION.
- Both conditions pass:BOTH_STABLE_NO_REOPEN.
- Only short condition passes:SHORT_ONLY_STABLE_NO_CONDITIONING_BENEFIT.
- Neither condition passes both replicates:NOISE_UNRESOLVED.
- Other mixed results:INCONCLUSIVE_NO_REOPEN.
- Missing data:INCOMPLETE_NO_REOPEN;hard failure:INVALID_RECORD_STOP.

**Every decision keeps candidate timing disabled.** A single favorable repeat
cannot rescue a failed condition,and zero observed violations in two workers
does not bound deployment failure probability. A conditioning signal would
justify a new independently predeclared control-validation plan,not reuse of
these selected blocks as performance admission. Inconclusive/noisy results
defer this timing route;do not launch indefinite assurance rounds.

## CPU evidence and queue

From `c/`:

`python -m pytest tests/test_dory_nr4_rr_noise_protocol.py tests/test_dory_nr4_performance_protocol.py tests/test_dory_nr4_g2_runner.py tests/test_dory_nr4_g1_admission.py -q`

**35 passed,48 subtests passed in2.90s.**

Tests verify failed-receipt binding,exact plan,reference-only allowlist,
mirrored order/affine-position balance,epoch quartet balance,work/event caps,
fixed gates,all noisy samples retained,partial/invalid/candidate records
rejected,all descriptive outcomes prohibit candidate timing,and early/middle/
final hard failures cancel analysis of later records. Synthetic contrasts are
tests,not measured noise improvements. Prior strict-admission regressions pass.

Next concrete work:implement a separate reference-only native path and
CPU-stub/nonce/Job/deadline/record-counter tests;verify module/input/output
identities before any diagnostic launch. Do not modify or retry the closed
G2screen. Installed NO_CHANGE,full-model/default/latency/VRAM/ceilings/
convergence and transfer savings remain unproved. Recipient campaigns deferred.

Transfer anchors:E104/E105 can conditionally transfer design/analysis code
and negative-control discipline,not conditioning success or a kernel speedup.
