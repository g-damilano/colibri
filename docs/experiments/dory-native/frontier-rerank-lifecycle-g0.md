# Frontier re-rank after unresolved reference noise

Baseline:`c3b91d4994297d7cd15e05359b108da9ae0b1acb`.
Requirements:R1preservation,R2useful measured gain,R3minimum discriminators,
R4scope/identity,R6deferred recipients,R9incomplete convergence.
Evidence E111/E112. No GPU work,production changes,timings or promotion.

## Feasibility-first ranking against NO_CHANGE

Rank denotes information priority **within a metric**,not a fitted probability
or a compensatory score. Engineering costs are qualitative;no numerical gain,
success likelihood,development-hour or transfer-savings estimate is supported.
Hard correctness/authority/measurement failures cannot be scored away.

| Disposition | Mechanism / metric | Evidence reused and constraint | Minimum discriminator / decision |
|---|---|---|---|
| **Deployment incumbent** | NO_CHANGE | Installed qualified packed/radix/prefix/arena path;zero new implementation risk | Retain until useful gains clear G0–G5 |
| **1 feasible warm-path information** | H-CPU-TOKENIZE:input preparation on native requests | `dory_serve.h` tokenizes before `dory_prefix_prepare`;even an eventual eligible hit does not bypass encoding. `tok.h::tok_encode` scans added tokens and ordinary spans anew;component cost and real repeat frequency unknown | Baseline-only CPU tokenization discriminator below;no memoization implementation or candidate timing yet |
| **Completed cheap applicability test;startup backlog only** | H-INIT-STAGING:batch immutable scale uploads | 217scale uploads/220explicit initialization waits confirmed from source and retained memory receipt. State initialization precedes READY and is not repeated per request | CPU lifetime witness below passes for staging and fails naive scratch reuse. Zero direct warm-request/decode saving;do not spend a native implementation build now |
| Low-priority memory G0 only | Scratch ownership/reuse or immutable-table sharing | State scratch ownership and asynchronous use need proof;singleton has no assumed multi-state sharing opportunity. Existing weight arena and live KVcompaction are already retained | First bound requested bytes/owner lifetimes for an actual workload;allocation requests are not physical VRAM savings. No alias patch or GPU run admitted |
| Deferred | M14NR4kernel timing / QNS / native-versus-HTTP boundary | M14reference-only controls fail;QNSgain unaccepted;M13physical provider/runtime lease remains HOLD. Desktop NR4policy does not silently qualify M13 | Independently qualify reference controls for the **actual new measurement scope** before any candidate timing;no warmup-only reruns or ETWsearch restart |
| Research backlog | Exact attention load reuse / small graph islands | Strict arithmetic/resource/lifetime risk;prior broad attention regressed;full-token graphs require289–481mutable updates | CPU applicability first only if a distinct mechanism can beat cost/uncertainty;no imported online-softmax precision change |
| Closed absent distinct mechanism | Q6rolling loads,grouped projections,BF16head arithmetic-only,row-occupancy sweeps,dead boundary KVplanes | Compiler already shares Q6loads;grouping/occupancy variants regress;head bandwidth evidence;local live-slot compaction already exists | Reuse negative evidence,not new assurance runs |

The old `FRONTIER_NEXT.md` matrix/serving rank is historical,not a current
GPU queue. Trace fractions53.44%decode/67.55%prefill remain scoped historical
traced ROI. They cannot budget CPU tokenization or state initialization.
No Amdahl forecast is valid without a matched end-to-end component fraction.
These are different objectives:startup,per-request preparation and decode
must not share an invented scalar “gain” ranking.

## Minimum executed discriminator:initialization scope and upload lifetime

Hypothesis H-INIT-STAGING:immutable host slices could replace per-scale source
reuse fences without changing the uploaded FP32 scale bytes.
Before implementing anything,ask whether these fences occur on warm requests
and whether naive fence elision is safe.

`c/tools/dory_lifecycle_g0.py::{scale_plan,source_contract,lifetime_discriminator}`
derives sizes from retained inventory and current source anchors:

- `c/dory_cuda_resident.h::{dory_device_init,dory_device_upload}`:
  72physical layers,not192virtual layers;alpha/gate and up-or-Qscale per layer,
  then output scale.217uploads,4,505,600bytes. Payload is not multiplied by loops.
- `c/dory_serve.h`:one`dory_state_init`before READY,then requests reuse/reset
  the state or restore prefix. Initialization fences remove **zero** waits
  from the warm request loop.
- `c/cuda_chain.cu::{cc_write,cc_finish}`:
  device writes use `cudaMemcpyAsync` and completion synchronizes the stream.
  Host source reuse requires a successful retirement proof.

CPU-only `DeferredCopies` deliberately retains source views until completion.
Synthetic byte payloads—not model scales or weights—exercise:

1. Reused scratch plus217successful scale fences:all217buffers match.
2. Same scratch with only a final fence:216/217buffers mismatch.
3. Immutable disjoint slices plus one final fence:all217complete buffers/
   4,505,600bytes match. Pending or failed completion prohibits staging release;
   failure is permanently latched and cannot be reset/retried.

This is an adversarial asynchronous **byte-lifetime model**,not execution of
the CUDA initializer,not an arithmetic proof or a proposed production patch.
Any future native implementation must preserve original `fabsf`/`sqrtf`/
multiply grouping and independently qualify actual error-path retirement.
The CPU model does not solve cleanup after a lost CUDA stream.

Source-derived proposal ceilings:

| Quantity | Existing | Hypothetical immutable staging |
|---|---:|---:|
| Scale-phase host payload |524288bytes|4505600bytes|
| Scale fences |217|1|
| Full explicit init waits (including2RoPEjoins/final submit) |220|4|
| Device scale allocations/uploads |217/217|217/217|
| Warm request-loop waits removed |0|0|

Extra scale-phase host payload3,981,312bytes (~3.797MiB). This is not a whole
process RSS or peak-memory prediction:later RoPEtemporary storage,allocator
granularity and failures differ. Requested device payload is unchanged;no
VRAMsaving assumed. `cudaMalloc` may still synchronize,so fewer explicit
waits are not fewer total barriers or a latency estimate.

Existing `packed-weight-arena-memory.json` independently records the same
217allocations/4,505,600scale bytes/220init waits. Reuse it for counts only:
its whole-state warm-init time is not an exclusive removable wait budget,
does not include a new candidate,and is not a matched current startup bound.

**Decision:**G0lifetime feasibility only;deprioritize implementation for the
warm-serving objective. Startup remains a conditional backlog if a later
matched lifecycle profile shows a decision-relevant fraction. No G1/G2credit.

## Selected next discriminator:EXP-CPU-TOKENIZE-BASELINE-001

**Question:**is exact native request tokenization large enough to warrant
any implementation work,especially for exact repeated rendered prompts?
This is a baseline-only CPU component observation,not an encoding cache.

Reuse `c/tests/dory_tokenize_harness.c` and `c/tok.h::tok_encode`;do not build
a CUDA engine or start the user endpoint. Before timing:

1. Bind actual Dory tokenizer JSON/native tokenizer/build macro/options hashes,
   source identity and rendered UTF8bytes. Match original special-token,
   pretokenization,NFC(if enabled),capacity and byte-length behavior.
   Snapshot/template identity is not inferred from user text alone.
2. Untimed short/long cases and held-out Unicode/special-token/capacity cases
   must yield complete repeated token-ID equality. Rendered-length estimates
   are not actual token counts. Model weights/inference are unnecessary.
3. Define fixed batch count/order,budgets,clock granularity,warmup,noise limits
   and stopping **before**timings. Qualify independent CPU reference/reference
   controls in this exact process/workload scope;no old GPUcontrol receipt is
   transferable. A conservative proposed ceiling is2%maximum/1%median RR
   variation plus5%drift;native recorder/control qualification still required.
4. If controls fail,stop/retain the invalid observations,do not retune until
   favorable. No candidate timing may run. No benchmark/recorder implementation
   or measurement approval is implied by this source-level plan.
5. Predeclare usefulness policy:component median below2ms for both histories
   provisionally closes *these tested tokenizer cases* for this effort.
   Above2ms only justifies further attribution/eligibility work,not a speedup.
   This is engineering usefulness policy,not a p-value or an end-to-end bound.
6. Exact-repeat eligibility is **unknown**. Synthetic repeats cannot estimate
   real request hit rate. Extended prompts can change BPEboundary behavior;
   do not assume reusable partial tokenization or modify prefix-cache semantics.

If useful and eligible,only then propose a separately reviewed exact-byte,
tokenizer-identity-bound mechanism with cold/miss/error/eviction/ownership
G1tests. Full rendered-byte equality,native token IDs,RNG/control state and
API/tools/cache behavior remain hard gates. Independently qualified matched
reference controls precede candidate timing,and G3–G5 precede integration.
Small CPUcomponent timing must never be presented as GPU-throughput or HTTP
TTFT improvement. No implementation/cache policy change is selected now.

## Verification and transfer

From`c/`:

`python -m pytest tests/test_dory_lifecycle_g0.py tests/test_dory_frontier.py tests/test_dory_serving_boundary.py -q`

**27 passed,66 subtests passed in0.62s.**
Tests cover217buffer planning/contiguous slices/byte parity and unsafe reuse,
failure-release latches,physical-versus-virtual accounting,source-scope/
expression drift refusal and historical-count consistency,plus existing
scope/serving-observer regressions. Source anchors are not a general Cparser;
source edits invalidate applicability and require review.

E111/E112 transfer only planning/lifetime/metric-separation discipline.
Recipient initializer/tokenizer/cache lifetimes require new source mapping;
no recipient campaign or measured transfer savings. Full-model/default,
actual latency/VRAMgains,hardware ceilings and convergence remain unestablished.
