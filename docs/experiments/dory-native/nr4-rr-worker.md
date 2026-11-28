# EXP-NR4-RR-WORKER-CPU-001

## Outcome and scope

**Separate reference-only worker/adapter CPU qualification passes61tests/
96subtests. Driver-linked host build is warning-clean and has NOT executed.**
Baseline:`69da7aeab775156d03bb235256640f607447be1d`.
Requirements:R1preservation/safety/authority,R2qualified measurement,
R3bounded DoE,R4identity,R6deferred transfer,R9incomplete closure.
Evidence E106/E107;see`nr4-rr-worker-tests.json`.

No GPU runs,diagnostic observations,conditioning benefit or candidate timing
in this increment. Installed NO_CHANGE and strict physical-exclusion admission
unchanged. Original G2failure remains final;no retry or threshold relaxation.

## Native implementation

New files:

- `c/tests/dory_nr4_rr_contract.h`:
  `nr4_rr_entry`,`nr4_rr_warmup`,`nr4_rr_schedule`,`nr4_rr_copies`.
- `c/tests/dory_nr4_rr_worker.cpp::main`.
- `c/tools/dory_nr4_rr_runner.py`:
  `sealed_plan`,`verify`,`prepare_identity`,`validate_command`,`invoke`,
  `normalize`,`run`,`bootstrap`.

The new10argument ABI has exactly one module path. Worker IDs RR1–4 bind
warmups64,4096,4096,64;fixed N1geometry is not caller-controlled.
Malformed scope/schedule/input lengths fail before explicit CUDA calls.
The native path checks UUID/device0/sm120/shared cap/known L2,strictly>2L2
rotating copies≤32,total owned bytes≤256MiB,and the sole loaded reference
function's registers46/local0/staticshared0/binary120 before launch.
No candidate branch,module path,selector or kernel recompilation.

One NaN-sentinel initialized full reference output must be finite and match
the first half of the retained hash-bound paired N1output **before warmup**.
The second output-sized slot preserves old N1allocation footprint and is an
unwritten`0xff` guard. Parity/guard failure prevents all warmup/timing.
This reuses known reference evidence,not an independent quantization oracle.

Warmup64or4096 is recorded in chunks≤256,each event span>0–20ms.
All12RRquartets are recorded with fixed256launches/batch,0.25–20ms batch
limits,separate enqueue/wall spans and early/late epoch labels.
Labels execute the same function/output address with rotation reset per batch.
The predeclared diagnostic retains noisy observations rather than ending on
noise;every such block still fails the fixed2%maximum/1%median/5%drift gates.
Safety/identity/correctness/timer/deadline/cleanup failures remain hard stops.

Native per-worker launch cap is12353(short)or16385(sustained),including one
correctness launch. Warmup event caps20ms/320ms,measured≤960ms/worker,
native deadline39s checked around batches;parent40s includes bootstrap.
Four workers maximum57476launches,3.84measured+0.68warmup event seconds,
180s campaign. These are limits,not observed live GPU cost or TDR proof.
GPU hangs require the external Job watchdog;it is not physical GPU isolation.

## Adapter,identity and containment

`prepare_identity` creates four immutable schedule files and a new private
identity without modifying old assets. It verifies17bound files including:
new host PE/native source/header/adapter/protocol,selected reference cubin,
original SASS/resource dumps,retained asset receipt,input manifest,N1weights/
activations and paired output. Public failed-result hash and sealed plan
bind prior evidence. Exactly one`.cubin` is allowed;adding the candidate
module,changing sources or swapping schedules fails qualification.

`verify` replays original kernel encoding/resource checks from retained
hash-bound dumps;no new extraction or GPU execution. The failed result's
reference-cubin SHA prevents substituting a candidate containing unchanged
NR1code. Native loaded-resource checks are additionally required during a
future live run,not proved by CPU stubs.

Fresh bootstrap waits for a nonce until assigned to a private Windows Job;
child rechecks command/files/reference hash/retained output/schedule.
No shell,arbitrary geometry or environment authorization bypass.
Parent bounds logs/output/deadlines,requires exit0/empty stderr/Job active0
and released owned files,then rechecks identities and normalizes all records.
Sampled file bounds are not filesystem quotas. Only owned Job processes may
be terminated. Enqueue/wall use one CPU clock;CUDA spans stay separate.

`run(...,authorized=False)` denies before identity/file access by default.
Explicit release is required even though desktop-coexistence policy is already
approved. Four-worker order/counters/budgets are sealed;failed attempts count,
no reset/retry. First/middle/final hard failure or expiry cancels later workers.
Noise remains a retained diagnostic endpoint;procedural`passed=true` means
complete records,**not**stable noise or qualified performance.
Every analysis outcome retains`candidate_timing_allowed=false`.

## CPU evidence and artifact receipt

From`c/`:

`python -m pytest tests/test_dory_nr4_rr_worker.py tests/test_dory_nr4_rr_runner.py tests/test_dory_nr4_rr_noise_protocol.py tests/test_dory_nr4_g2_worker.py tests/test_dory_nr4_g2_runner.py tests/test_dory_nr4_performance_protocol.py tests/test_dory_nr4_g1_process.py tests/test_dory_nr4_g1_admission.py -q`

**61 passed,96 subtests passed in18.69s.**

The actual native source is compiled against CPU-only CUDA stubs. Counters
check all four worker workloads,one module load and complete cleanup;failures
cover UUID/resources/L2/allocation/parity/sentinels/guard/warmup timer/cleanup.
Before-CUDA counters cover malformed scope,schedule and truncated retained
output. Stubbed output injection tests control flow,not GPU arithmetic.

Actual nonce/Job transport is exercised with the CPU-stubbed binary and real
hash-valid retained reference module/output **as data**;no CUDA driver calls
are possible in that test binary. Success normalizes full output;timeout
terminates owned work and releases log handles. Whole-campaign simulations
test48noisy quartets retained with no candidate admission,and hard stops at
first/middle/final attempt,parity failure and campaign expiry.
Prior paired-worker/process/strict-admission regressions are included.

Host-only real driver build:MSVC`O2,std:c++17,EHsc,W3/WX,MT`,link`WX,cuda.lib`.
No compile/link warnings. New PE SHA:
`f5c4f87e707f32c89263c38a5023501def478b5648a22aeb3015328fb70361b0`.
CPU-only identity verification passes17files/four schedules.
No new CUDA context,trace,process query,model loading,installed mutation,
clock/power/display change or unowned-process stop.

## Model,queue and transfer

The result reduces implementation/containment uncertainty only.
H-NOISE-CONDITIONING(64versus4096reference warmup) remains unobserved;
thermal/cache/desktop/driver/host explanations remain alternatives.
Static correctness and CPU simulation do not forecast measurement stability.

Next:review the sealed new artifact/identity,then one explicitly released
reference-only diagnostic campaign under the approved desktop policy,with
all predeclared samples and hard-failure stops. No candidate screen may be
reopened from its outcome;any conditioning signal needs fresh validation.
Keep old failed G2worker/receipt and original128case corpus unchanged.

Transfer only CPU-verified identity/containment/reference-control mechanics
conditionally via these exact symbols and E106/E107. No measured recipient
savings or kernel effect. Real workload latency/VRAM,hardware ceilings,
full-model/default/G3–G5 and convergence remain unqualified;recipient campaigns
deferred. No upstream PR or promotion.
