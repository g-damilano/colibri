# Dory production-performance work

## Scope and preserved reference

The installed experimental desktop runtime and `aadc967` numerical evidence
remain the correctness reference. This effort does **not** yet satisfy the
production objective. No production-performance completion or competitive
throughput claim is made. Installed binaries/configuration are not being
replaced during profiling.

## Latest opt-in qualified paths (2026-11-28)

The historical sections below describe earlier default comparisons. New
packed-prefill, serial-packed and CPU-radix selectors remain **default off**:

```text
GQ_EXACT=1
DORY_CUDA_RESIDENT=1
COLI_CUDA_F32T=0
COLI_CUDA_BD_FLOAT_PACKED=1
COLI_CUDA_BD_FLOAT_PACKED_DECODE=1
DORY_CPU_SAMPLE_RADIX=1
```

These are startup controls, not live request switches. Keep existing model,
depth, context and cache settings; no installed configuration is changed.
Packed arena remains a separate opt-in memory optimization.

- Packed prefill: +31.17% short/+22.49% long G2; G1–G5 evidence retained.
- Serial packed: +26.49% short/+19.12% long; held-out depth2/history256
  approximately+39% in both caches, exact final hashes and independent NVIDIA
  numerical checks. These are different workload blocks, not additive gains.
- Real warm prefix-hit native-gateway factorial: combined serial+radix
  full-sort throughput+82.38% short/+56.76% long versus both off; independent
  new-prompt, balanced serial-on radix confirmation+43.11%/+28.59%.
  Nucleus does not show a useful established radix gain. This is **not**
  HTTP/OpenCode full-agent or cold-start latency.
- Combined API/tools/cancellation/prefix/actual-kernel gates pass.
  Frozen consolidated revision`1af3c5d5` passes3070 full-suite tests plus10
  fixture supplements,4040 combined subtests,806 remaining skips.

Grouped projections are **rejected**:−6.64% short/−5.38% long despite bitwise
correctness and fewer chain operations. Their archived patch is evidence,
not a retained production feature. Source-only graph feasibility and isolated
Q-norm/scale research do not establish further gains.

See `STATUS.md`, `CAUSAL_MODEL.md` and the `matrix-serial-packed-*`,
`sampling-native-*`, `fast-combined-*`, `grouped-g2-screen.json` evidence.

## Retained exact multi-row format specialization

The final strict build specializes Q5_K/Q6_K format decoding only for multiple
activation rows, sharing the original arithmetic body. Serial execution keeps
the generic kernel; `COLI_CUDA_BD_FLOAT_STATIC=0` retains the selectable generic
reference. Default selection is verified with this variable **unset**.
No arithmetic-expression/precision, packed-weight/layout, shared-memory
geometry, depth, context, matrix-call or output-projection changes.

Six rotating-order trace-free repetitions per mode, four loops / `per_loop`,
capacity 256, batch 8, identical complete final benchmark logits:

| Workload | Original backend (tok/s) | Fresh generic (tok/s) | Final default (tok/s) |
|---|---:|---:|---:|
| Decode, 32 tokens, full logits | 32.0854 | 31.9650 | 32.0361 |
| Prefill, 64 positions, final logits only | 86.1375 | 86.4994 | 94.2050 |

Prefill improves **9.37%**; decode is effectively unchanged (-0.154% against
the original, not a claimed decode improvement). Tracing and event timing
are disabled. These are internal workload rates, not external-reference
throughput or agent latency. `exact-float-static-final.json`.

The final build passes 257 existing / 515 Dory checks, 16 independent NVIDIA
depth/cache comparisons, both-cache gateway/HTTP/SSE/stops/replay/cancellation,
HTTP tools, eight short prefix cases and both wrapped-window prefix cases.
`exact-float-static-final-validation.json`. The selector-unset Nsight run
verifies eight actual specialized kernel launches and bitwise-invariant final
logits. Matching original launch shapes execute **2.40–3.69% fewer warp
instructions**; no cache flush/clock lock, strict application replay.
`exact-matrix-counters-prefill-static-final.json`.

Earlier v1 specialized serial kernels as well, but showed no serial benefit;
that path was removed rather than promoted. V2 restricted specialization to
multiple rows and passed a separate six-repetition test (+9.59% prefill,
unchanged decode). Both exact trial sources/results are retained as source
patches and structured summaries; v2's zero-context patch requires
`git apply --unidiff-zero`. The general suite's four failures when forced into
`GQ_EXACT=1` reproduce on the unchanged original backend; the general suite's
default integer-activation bit comparisons and Dory's exact-mode checks are
run with their appropriate settings, without suppressing the failed attempt.

## Rejected shared-padding input sums

The later Q5_K shared-padding input-sum trial is **rejected**, not a retained
optimization. It passes 16 NVIDIA comparisons and bitwise benchmark logits,
but six rotating-order repetitions measure decode **32.0552 → 27.2434 tok/s**
(-15.0%), prefill **94.4480 → 88.8739** (-5.9%). The validated format-specialized
production source was restored; trial source/results remain archived.
`exact-float-sums-v1.json` / `.patch`.

One same-backend Q5_K decode matrix executes fewer instructions
(12.831M → 12.077M), with more active warps (54.17% → 92.42%) and fewer
registers (64 → 40), yet grows 27.072 → 40.896 us. Shared-memory bytes are
unchanged. Shared read wavefronts increase 330,367 → 393,282, and L2 requests
475,136 → 3,637,678 sectors, despite similar DRAM bytes. Local load/store
sectors stay zero; barrier-stall percentage decreases. Thus neither "more
occupancy is faster" nor a simple spilling/barrier explanation fits the data.
The whole candidate worsens internal cache traffic; exclusive causality is
not established. `exact-sums-stalls-{0,1}-v1.json`,
`exact-sums-local-{0,1}-v1.json`. Raw traces stay private.

## Historical hardware-counter gate (now resolved)

The user subsequently enabled access; successful authorization and actual
counter collection are documented in
[Cross-request prefix and hardware counters](#cross-request-prefix-and-hardware-counters-2026-11-28).
The following retains the original blocked checkpoint, not a current request
for permissions.

Before downloading another profiler or claiming instruction/cache/DRAM
metrics, the read-only `dory_counter_access.py` probe used the existing private
CUPTI SDK to query counter availability. CUDA device/context initialization,
profiler initialization and the image-size query succeed, but fetching the
actual availability image returns **35 /
`CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`**. `hardware-counter-access.json`.

No sampling session, kernel replay, driver-setting change, elevation or
permission bypass was attempted. No hardware-counter metrics were collected.
Prior CUPTI kernel-active/runtime API timings are a different capability and
must not be represented as instruction throughput or cache/DRAM traffic.

User/admin action is required according to
https://developer.nvidia.com/ERR_NVGPUCTRPERM . Current Windows NVIDIA App:
**System → Advanced → Developer → Manage GPU Performance Counters**.
Alternatively, an administrator can run only the profiling process elevated.
The agent pauses for that security-sensitive choice rather than changing
policy autonomously. The equivalent GPU-reference baseline and targeted
optimization remain pending, not qualified by this probe.

## CUPTI kernel-active versus host API baseline

`resident-cupti-baseline.json` replaces event-interval attribution as the
preferred kernel-active evidence. An original standalone collector uses the
official, checksum-verified CUPTI 13.2.23 SDK privately; only the profiling tool
loads it, after model load and one completed warmup. Concurrent-kernel activity
does not force kernel serialization. Production inference has no CUPTI
dependency. Raw traces remain private. No installer, registry, permissions or
global environment changes were used.

Three alternating trace-free/traced pairs, same executable/backend/checkpoint,
four loops/per-loop, context capacity 256, FP32 arithmetic:

| Workload | Trace-free tok/s | Traced tok/s | Kernel-active union / ROI | Matrix share of kernel duration |
|---|---:|---:|---:|---:|
| 8 serial full-logit forward positions | 32.0508 | 31.9121 | 77.53% | about 84.3% |
| 64-position batch-8 final-head prefill | 85.0186 | 83.9264 | 80.33% | about 87.1% |

All six traces contain zero dropped/error records and preserve paired complete
final-logit hashes. Actual launch counts are **17024** for eight decode-shaped
positions (**2128/token**) and **33202** for the prefill prompt, including 6145
matrix and 18432 attention launches. Earlier chain counters are **not launch
counts**, as already qualified; CUPTI now measures the difference.

Decode median active union is 194.378 ms, matrices 163.779 ms and attention
4.271 ms. Prefill median active union is 612.528 ms, matrices 533.221 ms and
attention 52.257 ms. These are traced-process execution timestamps, not event
intervals including host submission gaps. Attention's kernel-active shares
(about 2.2% decode / 8.5% prefill) are smaller than its event-interval shares.

Host runtime launch API intervals are measured independently: median unions
207.782 ms decode and 709.948 ms prefill. **These overlap GPU work** and include
nested driver activity, backpressure and trace costs; they are not pure CPU
instruction overhead and must not be added to GPU execution time. ROI without
a traced kernel includes transfers and host scheduling/waits, not exclusively
launch overhead. Activity tracing does not measure DRAM bandwidth or prove
device-wide occupancy. A strict synthetic analyzer test checks union overlap,
ROI clipping, and rejection of dropped/missing/unknown timestamps.

One strict host build initially rejected direct FARPROC-to-function casts;
size-checked pointer representation copies fixed the Windows loader without
disabling warnings. The collector itself compiled under MSVC `/W3 /WX /MD`.

### Exact row-reuse candidate

The measured matrix dominance motivated reusing decoded packed weights across
more FP32 input rows in the existing `bd_gemv_f_k` kernel. In the archived
candidate only, optional
`COLI_CUDA_BD_FLOAT_NR=1|2|4|8` controls its maximum tile rows; actual rows remain
bounded by the device's shared-memory limit. Invalid settings fail dispatch.
The default is still 4 and single-row decode keeps the same kernel. GQ_EXACT
remains enabled, with no activation quantization or changed scalar arithmetic.
This extends a reusable Colibri primitive, not a checkpoint-specific matrix
implementation.

The first candidate builds warning-free and passes 257 existing / 515 Dory
checks plus 24 independent NVIDIA depth/cache final-vector comparisons.
However, three rotating-order timing-disabled repetitions **reject** both
alternatives: row2 73.3977 prompt tok/s, row4 85.5353, row8 74.4466. The observed
decode variation is not an improvement because all settings execute the same
single-row kernel. `exact-float-rows-v1.json`. Row4 stays the default.

Resource/activity probes show row4 matrix-active sum 530.824 ms for the prompt;
row8 totals 626.503 ms (478.641 ms in its row8 kernel plus 147.862 ms in the
shared-memory-limited row4 fallback). Captured matrix variants use at most 80
registers/thread, up to about 92–97 KB dynamic shared memory, and report zero
local bytes/thread. This does not measure occupancy or spill traffic, but
does not support a claim that observed local-memory allocation caused the loss.

The next archived revision offered `COLI_CUDA_BD_FLOAT_X=global` for **multi-row only**:
reuse identical FP32 global input values through the device caches without
reserving/staging a shared-input tile. Decode remains the reference shared
path; defaults stay shared/4. Packed decoding, float accumulation order and
GQ_EXACT do not change. This tests shared-memory/locality tradeoffs rather than
assuming more row reuse wins.

That revision builds warning-free, passes 257 unchanged / 515 Dory device
checks and all 24 independent NVIDIA depth/cache comparisons, but is also
**rejected** by timing-disabled rotating-order tests:

| Multi-row input / maximum rows | Median prompt tok/s | Relative to shared/4 |
|---|---:|---:|
| Shared / 4 | 84.4651 | 1.0000 |
| Cached global / 4 | 62.4691 | 0.7396 |
| Cached global / 8 | 62.5474 | 0.7405 |

`exact-float-input-v2.json`. Single-row decode remains bitwise invariant; its
small timing variation is not a gain. Post-revision CUPTI matrix-active sum
rises from 540.218 ms to 793.302 ms, while dynamic shared memory falls to zero
and reported local bytes/thread stay zero. Merely removing shared-input traffic
is not an optimization; this evidence does not identify cache misses, DRAM
traffic or occupancy. `exact-float-input-reprofile.json`.

The rejected global8 candidate passes actual four-loop gateway/HTTP text/SSE,
replay/cancellation/recovery/stop/EOS/completions including cleanup:
`exact-float-input-api.json`. Numerical and API success does not override the
performance regression.

**Retention decision:** restore the original `c/cuda_bd.cuh` exactly at the Git
content level. No slower optional kernels, dispatch branches or environment
knobs remain in the production kernel; shared/4 and earlier resident/prefill
gains are preserved. No new inference speedup is claimed this cycle. The
experimental source is retained only as
`exact-float-locality-candidate.patch`, verified by `git apply --check`.
Apply it only in a disposable build tree to reproduce the experiment; the trial
runner now requires `--candidate-header` naming the actual patched source.
The runner was checked to reject the restored, unpatched production header
before model access or GPU execution. Initial MSVC collector linker side-products
landed in the working directory; those own files were moved to private build
storage. The build command now sets `/IMPLIB` explicitly, and a strict rebuild
verified that both import library and export object stay under the private
output directory. Neither side-product was published.
Private binaries/raw traces remain outside Git, with hashes in structured
evidence. Dominant matrix costs remain open, not a diminishing-return finding.

## Resident device intervals and prefill scheduling (2026-11-28)

`resident-device-timing.json`: opt-in `DORY_CUDA_TIMING=1` allocates reusable
CUDA timing events once, brackets stage submissions on the existing chain stream,
and collects completed intervals after the normal logits read. No per-stage
wait is introduced. Headless diagnostic calls do wait to collect their events;
timing-disabled execution remains the throughput path. Old DLLs reject timing
requests through the appended size-versioned callbacks; no fallback.

Three alternating disabled/enabled repetitions per configuration, original
checkpoint, context capacity 256, one warmup then 16 full-logit positions:

| Four-loop per_loop stage | Median interval ms/token | Share of instrumented intervals |
|---|---:|---:|
| Matrices | 26.3678 | 69.01% |
| Attention (scores/FP64-sum softmax/values/KV) | 3.8504 | 10.08% |
| Standalone normalization | 3.1357 | 8.21% |
| Fused residual | 2.3281 | 6.09% |
| Pointwise | 1.6472 | 4.31% |
| RoPE | 0.8627 | 2.26% |

All paired final-logit hashes are identical. Instrumentation reduces observed
throughput from 32.1783 to 26.0466 tok/s. **These intervals include stream idle
gaps between host submissions and timing-event overhead**; they are not pure
kernel-active times, a CPU launch-cost breakdown, or DRAM bandwidth. They
support prioritizing matrix reuse/batching, not a precise hardware bound.
The fresh strict backend passes 257 unchanged chain checks and 515 Dory checks.

The first batched prefill candidate uses `DORY_PREFILL_BATCH=1..128` to size
reusable activation scratch at state creation (default 1, not promoted).
`dory_prefill` validates the entire token span before mutation, handles
continuation from existing KV, and computes only final-position logits.
Per-loop cache slots permit layer-major row batches: existing chain matmuls
process several FP32 rows, pointwise/norm/residual stages process row batches,
and existing RoPE uses per-row position-table offsets. Attention appends and
consumes each row chronologically before overwriting a sliding-ring row;
no batch-wide KV overwrite can evict an earlier query's visible history.
The last hidden row is copied to the decode entry slot once per chunk.

`last_loop` deliberately remains token-major, as do debug traces whose callback
ordering is part of the reference interface. This is explicit serial execution,
not silent cache-mode substitution. GQ_EXACT remains set: packed GGUF matrices
reuse the backend's existing FP32 multi-row block decoder, not reduced-precision
activation tensor-core paths. No new matrix or attention kernel is introduced
for batching. Tiny and original-checkpoint fixtures pass all eight depth/cache
cases at batch capacity 8, including existing-prefix KV, repeated window-2
wraps (tiny fixture), reset, subsequent decode, and invalid token/capacity
guards. Four-loop real-checkpoint projection calls for a 14-token continuation
drop from 10753 to 1537; last_loop retains the serial count.

`batched-prefill-performance.json` contains three alternating serial/batch-8
runs per configuration. Sixty-four prompt positions after one warmup token,
context capacity 256, one final output head, exact activations and unchanged
checkpoint/depth:

| Depth/cache | Serial prompt tok/s | Batch-8 prompt tok/s | Ratio |
|---|---:|---:|---:|
| 1 / per_loop | 89.2318 | 226.0774 | 2.5336x |
| 4 / per_loop | 33.6186 | 85.4158 | 2.5407x |
| 4 / last_loop | 33.4158 | 33.5211 | 1.0032x (serial/noise) |

Four-loop per-loop prompt time is 0.749276 s, with **49153 → 6145 matrix API
calls**, zero chain-counted H2D bytes and 524288 D2H bytes for the single final
logit vector. These counters omit implicit kernel-parameter/control traffic
and are not bus measurements. This is short-prompt prefill, **not decode ITL,
complete end-to-end TTFT, or an external competitive-reference benchmark**.
The legacy profiler's ITL-named fields are explicitly labelled
`one-prefill-span-not-ITL` in span mode; use `prefill_span_seconds`.

Serving uses the validated-span API with cancellation checks between configured
chunks; default capacity is still 1 and installed binaries are untouched.
Independent NVIDIA final-logit gates now pass all eight depth/cache cases at
position 14 (initial prefix token plus 14 prompt tokens), worst error
`0.00005137920379638672`, unchanged RMSE/cosine/exact-top-1 gates:
`batched-prefill-nvidia.json`. Real four-loop batch-8 gateway/HTTP acceptance
passes text/SSE/replay/cancellation/stop/EOS/completions including cleanup:
`batched-prefill-serving.json`. Tiny capacity-3/capacity-16 and capacity-8 timed
fixtures add 24 passing depth/cache cases, with malformed batch settings rejected.

Post-optimization reprofile, three alternating disabled/enabled four-loop
batch-8 runs over 64 positions: disabled median 86.0558 prompt tok/s, timed
77.5576. Instrumented per-token stream intervals: matrices 8.6870 ms (67.76%),
attention 3.0405 ms (23.72%), normalization 0.4325 ms (3.37%), residual 0.2850
ms (2.22%), pointwise 0.2676 ms (2.09%), RoPE 0.0948 ms (0.74%).
`batched-prefill-followup.json`. Entire final logits remain bitwise identical
with timing enabled. These timings include submission gaps/event overhead;
headless diagnostic collection also waits per chunk, unlike production.
They identify remaining matrix and attention work but **do not** establish
isolated launch overhead, physical bandwidth, or diminishing returns.

A reproducible telemetry wrapper is:
`dory_profile_run.py --resident --prefill --batch 8 --repeats 3` plus the usual
engine/model/scratch/output arguments. `--device-timing` is diagnostic only.

## Initial baseline (2026-11-28)

### First resident-forward comparison

`resident-performance-comparison.json` summarizes three fresh-process runs
per configuration, using the **same newly compiled executable/backend** for
both schedules. Original checkpoint, FP32 activations/KV, unchanged depth,
context capacity 256, one warmup token and 32 teacher-forced full-logit forwards.
GPU work was serialized after numerical tests; baseline and resident groups
were not interleaved. There was no desktop/installed runtime replacement.

| Depth/cache | Matrix offload median tok/s | Resident median tok/s | Ratio |
|---|---:|---:|---:|
| 1 / per_loop | 37.1183 | 85.1872 | 2.2950x |
| 4 / per_loop | 14.1655 | 32.0031 | 2.2592x |
| 1 / last_loop | 37.1435 | 84.8594 | 2.2846x |
| 4 / last_loop | 14.2872 | 32.3278 | 2.2627x |

Four-loop per-loop median mean ITL is 31.2470 ms. The chain counters report
zero H2D and 524288 D2H bytes per token (the entire FP32 logit vector), versus
22161408 bytes of activation round trips in the matrix-offload schedule.
Both preserve 769 matrix calls/token; the improvement eliminates their
host/device activation round trips and host attention/norm/recurrent work,
not model computation. Device-resident matrices now additionally include the
packed embedding table, without a second converted copy.

The corresponding 218.749 logical matrix GB/s is **not** measured DRAM
bandwidth. Sampled GPU/memory-controller utilization and VRAM peaks include
load/warmup and other GPU users; they do not prove compute-stage occupancy or
isolated model VRAM. Full records:
`resident-performance-offload.json`, `resident-performance-device.json`.
This is not batched prefill, sampled autonomous decode, an external NVIDIA
reference throughput comparison or diminishing-return evidence. Hundreds of
matrix calls plus many pointwise/reduction launches remain per token; device
sampling, prompt batching and launch/graph reduction remain high-priority work.
The measured resident counter totals are 2706 chain-counted operations and
one host wait per full-logit token. Matrices account for 769 of those operations.
These API counters do not measure device execution time or actual kernel
launch counts (some operations launch several kernels).

Current integration note: `DORY_CUDA_RESIDENT=1` now selects a complete serial
device forward schedule with shared packed physical weights, device embeddings,
activations/reinjection, exact-normalization primitives, scaled pointwise gates,
FP64-softmax-denominator attention and FP32 ring/global KV. The host schedule
remains the default. This is **not batched prefill** and has not yet been
promoted into installed Colibri. See the current checkpoint in `STATUS.md`.

The tiny full-forward depth/cache tests assert zero H2D bytes within each token,
and logits-only D2H; test-only hidden inspection happens outside those counters.
Device attention is checked against an independent scalar oracle over 12
configurations and repeated ring wraps. These are correctness/transfer claims,
not throughput claims. The profiler now distinguishes resident versus
matrix-offload execution and device versus host KV. Resident chain counters
replace synchronous-matrix transfer estimates. Synchronous per-matrix timing
is unavailable in resident mode; its zero-valued legacy timing fields must not
be interpreted as zero GPU matrix work. Final-head-only runs label intermediate
latency samples as enqueue times, not completed-token ITL.

`performance-baseline.json` contains the high-resolution Windows QPC run.
`performance-baseline-coarse-clock.json` retains the preliminary OpenMP-timer
run; that timer had millisecond granularity and is not the preferred evidence.

Workload: original unmodified Q5_K_M GGUF, RTX 5080 / driver 610.88,
one warmup token, then 32 teacher-forced synthetic token IDs, context capacity
256, FP32 exact-block-decoding path, no sampling or depth reduction.
This is **serial full-logit forward throughput**, not batched prefill, sustained
long-context decode, TTFT or end-to-end agent throughput.

| Loops / cache | tok/s | mean interval | matrix API time | calls/token |
|---|---:|---:|---:|---:|
| 1 / per_loop | 32.98 | 30.32 ms | 85.42% | 289 |
| 4 / per_loop | 12.72 | 78.59 ms | 85.48% | 769 |
| 1 / last_loop | 33.52 | 29.84 ms | 85.52% | 289 |
| 4 / last_loop | 12.92 | 77.41 ms | 85.47% | 769 |

Four-loop per-loop sends 10,233,856 bytes of activations H2D and returns
11,927,552 bytes D2H **per token**. These counters are derived from actual
matrix API shapes and its source-defined blocking copies, not CUPTI bus
measurements. The matrix timer includes launch, copies and blocking result
wait; it does not isolate kernel execution. The 289 unique matrix tensors
occupy 2,992,046,080 bytes on the device regardless of recurrent depth:
physical recurrent weights are already shared.

At four loops, logical matrix accesses total 6,835,240,960 bytes/token.
The quotient of logical bytes and wall time is ~87 GB/s; this is **not measured
DRAM bandwidth** (cache behaviour and decoder work are not accounted for).
Sampled GPU utilisation peaks at 38% in the QPC run. Telemetry averages include
load/warmup and other resident desktop allocations, so they are not steady-state
kernel utilisation or isolated model VRAM measurements.

### Dominant costs and first decision

1. Hundreds of mandatory host round trips between matrix calls; CPU attention,
   gates and norms force activations back to the host. Prioritise a fully
   device-resident chain using existing `cuda_chain.h` / packed-matrix kernels.
2. CPU-side attention and normalisation (~14.5% residual time at this short
   context, without claiming a clean exclusive CPU profile).
3. Every prompt token computes the 131072-way output projection even when only
   final prompt logits are consumed. Defer unused projections, then implement
   genuinely batched causal prefill with independently checked recurrence and
   last-loop semantics. Projection deferral alone is not batched prefill.
4. Sliding layers currently allocate full context KV, rather than a bounded
   window. Implement and validate ring layouts before long-context GPU planning.

The device-resident chain, batched prefill and ring KV remain priorities, not
implemented optimisations. Output-head deferral is implemented below.
Do not infer diminishing returns or a bandwidth roof from these initial runs.

## Architecture audit

Dimensions, tensor shapes, layer pattern, recurrence partitions, dual RoPE
profiles and cache mode already come from validated metadata. Current
restrictions still include:

- maximum four loops in loader/schema/CLI/serve/profile metadata;
- positive input/recurrent/output partitions and a pattern containing both
  local and global attention;
- Q5_K/Q6_K and floating matrix formats only;
- fixed normalization equation/epsilon contract rather than a versioned
  extensible architectural contract;
- CPU-only attention, normalization and KV; token-at-a-time prefill;
- fixed implementation limits and insufficient general overflow/resource tests.

Each restriction must either become metadata-driven with parameterised tests
or remain an explicit supported-feature boundary. NVIDIA's 4B dimensions must
not enter a generic GPU kernel or resource policy.

## Toolchain investigation

`dory_msvc_toolchain.py` downloads only missing compiler packages from the
official Microsoft VS 2022 channel, verifies payload SHA-256, and reuses the
existing Windows SDK. It writes only a private temporary tree: no installers,
registry changes, system PATH changes or compiler redistribution. Microsoft
components retain their separate licence; the script does not grant or accept
licence terms. The prior Build Tools installation remains untouched.

Discovery/download structure was informed by mmozeiko's portable-MSVC gist
`7f3162ec2988e81e56d5c4e22cde9977`; this is a new minimal downloader, not a bundled
copy of that tool. It omits SDK download, MSI execution and cleanup/deletion.
Toolchain versions/official payload hashes are recorded separately.

NVCC 13.2.86 now finds Microsoft C++ 19.44.35230. The first compilation reached
the host compiler but failed `Host compiler targets unsupported OS`. Evidence
and NVIDIA forum reports identify a legacy `VC/Auxiliary/Build/vcvars*.bat`
layout probe, even with `--use-local-env`. Functional adapters now forward to
the actual private compiler/SDK environment. No compiler-version bypass flag
is used. The fresh full backend now **compiles with zero warnings**, with
CUDA and MSVC warnings treated as errors. Structured artifact/source hashes:
`fresh-cuda-build.json`. Runtime execution/numerical tests are separate gates
and are still active.

The layout fix advanced the full build through device compilation to linking.
It then failed on missing `OLDNAMES.lib`: that CRT library is carried by the
additional official x64 Store CRT package, now included in the private compiler
assembly (no Store runtime is selected for inference). NVCC/MSVC warnings also
identified two GPU `INFINITY` initialisers and a Windows signed/unsigned grid
comparison. Infinity is now constructed from its exact IEEE bits in those
device expressions; the comparison uses explicit unsigned 64-bit arithmetic.
The rebuild treats both CUDA frontend and MSVC host warnings as errors.
The chain test itself exposed the same host infinity macro warning and three
previously implicit double-to-float reference-error conversions under `/WX`.
The infinity is now `numeric_limits<float>::infinity()` and the already
existing conversions are explicit; thresholds and arithmetic are unchanged.

## First retained optimisation: omit unused prompt output heads

`dory_forward` remains the full-logit correctness interface. The new internal
`dory_forward_logits(..., need_logits)` executes exactly the same layer and KV
updates, optionally omitting only the output projection and logit scaling.
The server requests logits at the final prompt token and on every decode
step, never at unused intermediate prompt positions. This is **not batched
prefill** and does not address the dominant host/device round trips.

CPU and CUDA fixture gates each pass all eight depth/cache combinations:
bitwise final logits, hidden state and complete KV arrays; unchanged output
buffers on omitted-head steps; reset/thread/isolation/capacity gates; and
exactly three fewer matrix calls for a four-token prompt. Evidence:
`deferred-head-{cpu,cuda}-state.json`.

Paired 32-token real-checkpoint probes (`deferred-head-control.json` and
`deferred-head-final.json`) reduce measured output heads from **32 to 1** and
preserve the FNV-1a hash of the entire final logit vector in all four cases.
Logical matrix accesses fall by 20,803,747,840 bytes per case, and activation
downloads by 16,252,928 bytes. Hash agreement is supporting evidence, not a
replacement for the fixture's direct bitwise comparisons.

Observed one-loop throughput rose from 33.35 to 35.12 tok/s; four-loop per-loop
was 13.01 versus 13.10, while four-loop last-loop was 13.03 versus 12.96.
These short, single-pair timings do **not** establish a robust four-loop speed
gain. A temporary HTTP acceptance run was launched in the same development
interval, and CPU compilation was active, so these are preliminary work-count/
parity probes, not isolated performance claims. Further comparisons must
serialize GPU benchmarks and report run-to-run variation.

The real HTTP CUDA gate also passes nonstreaming, SSE equality, exact replay,
stop strings and text completion: `deferred-head-api.json`. Installed desktop
binaries remain unchanged. New-backend numerical/non-Dory regression gates
are still required before promotion.

## Device-resident implementation constraints

Reusing `cuda_chain.h` is the preferred architecture, not a new parallel
inference backend. Its versioned optional operation table supports old DLL
rejection without silently running a partially accelerated model.

- Reuse resident `ColiCudaTensor` objects and chain `matmul`, buffers, streams,
  attention/window/ring operations, copy/zero and existing three-part TF32
  FP32 GEMMs where numerically applicable. No duplicated recurrent matrices.
- Dory's normalisation needs float32 products with a double sum, the existing
  epsilon placement and two float32 output multiplies. Generic chain float32
  RMSNorm is **not** assumed equivalent. Introduce a dedicated operation or
  precision-preserving mode and test it; do not silently lower accumulation
  precision to reuse an incompatible primitive.
- Preserve RoPE rotation ordering, Q/K normalisation placement, per-channel
  squared QK/gate scales, recurrent input reinjection and alpha residual
  interpolation. Do not fold expressions across rounding boundaries without
  numerical evidence.
- Plan cache allocations per **virtual** layer with physical-weight sharing:
  `per_loop` gets distinct recurrent slots; `last_loop` aliases the physical
  recurrent slot. Local attention gets a bounded ring and global attention
  gets the requested capacity. Check all products and limits before allocation.
- A naive layer-major prefill in `last_loop` overwrites cache entries that
  token-major reference execution would still read. Initially retain serial
  execution for that mode, explicitly, until a validated batching algorithm
  preserves its defined semantics. `per_loop` batching also needs independent
  oracle tests, not just equivalence to the current serial implementation.
- The packed-block backend intentionally avoids reduced-activation-precision
  tensor-core GEMMs under `GQ_EXACT`. Preserve that policy; use a validated
  precision-preserving path rather than clearing exact mode to obtain speed.
- Preallocate reusable state/scratch and device-owned scales; upload at model/
  state creation, not each token. Validate cancellation/reset/replay and error
  teardown before enabling prefix reuse or CUDA Graph replay.
- The residual stream need not be copied before every layer: projections read
  it without overwriting it, then the tested fused residual operation can
  replace it in place once the branch is ready. Preserve only the recurrent
  input snapshot required by reinjection; do not port the reference's scratch
  copies mechanically.

No full-GPU implementation is claimed in this design checkpoint.

## Fresh-kernel execution gate: first attempt failed, retained

The strict chain test **compiled and executed actual newly built GPU kernels**:
253 checks passed, four failed. See `fresh-cuda-chain-first-attempt.json`.
Failures concern the selected-attention test and the injected lost-device path;
they must not be skipped or represented as passing.

Both DLL and test executable imported only their own statically linked MSVC CRT
(PE dependency evidence is recorded). The failing tests mutate `_putenv_s` in
the executable and expect `getenv` in the backend to see those changes.
Separate static CRT environment copies are the working hypothesis, **not yet
a proven diagnosis**. A strict `/MD` shared-CRT build of both artifacts is now
running, followed by the same unchanged chain assertions, eight Dory state
cases and both-cache/depths-1–4 NVIDIA/CPU numerical checks. Installed backend
and desktop configuration remain unchanged.

### Resolution

The shared `/MD` build passes **all 257 unchanged chain checks**, all eight
Dory state cases and all eight NVIDIA/CPU numerical cases. The worst NVIDIA
absolute error is **0.000104904175** (limit unchanged at 0.001); all original
RMSE/cosine/top-1 gates pass. This isolates the static-CRT environment-copy
failure from a device arithmetic defect. The original failed run remains
available. Evidence: `fresh-cuda-build-shared-crt.json`,
`fresh-cuda-numerical.json`, `fresh-cuda-state.json`.

The fresh default CPU build also passes with zero warnings and strict upstream
GLM TF **32/32**, greedy **20/20**:
`optimisation-default-cpu-build.json`. Installed binaries are still untouched.

## Dory-specific resident primitives (not yet engine-integrated)

`dory_cuda_kernels.cuh` implements parameterised normalization and a fused
residual/branch normalization → alpha interpolation → output normalization.
Unlike generic chain RMSNorm, these use FP32 products/pointwise operations and
FP64 reductions, preserving the existing Dory arithmetic contract. Explicit
rounded operations prevent unintended multiply/add contraction. Epsilon and
dimensions are supplied by the caller.

Register tiles retain normalized inputs and mixed residuals across reductions
through width 8192; unusually wide rows use a bounded-register reread/scratch
fallback instead of an unbounded local array. Residual inputs are read twice
to avoid retaining two additional wide vectors per thread; the mixed
activation stays in registers on the tiled path. This is a resource tradeoff,
not a claim of optimal bandwidth or occupancy before integrated profiling.

Actual standalone device execution passes **162 cases with zero differing
float bits** from independent host equations: normalization in place, fused
residual out of place and in place; 18 widths from 1 through 16384 × row
counts 1, 3, 32. Tests include non-power-of-two sizes, register/fallback
boundaries, zero/tiny rows and untouched padding. The initial strict compile
diagnosed unused one-element placeholders only in the fallback specialization;
they are now explicitly marked intentional, not warning-suppressed.
Evidence: `device-primitives.json`.

Optional callbacks appended to the existing size-versioned CUDA chain table
reuse its device buffers and stream. The host adapter validates buffer/device
ownership, extents without overflowing products, nonoverlapping row strides,
positive finite/non-underflow epsilon and safe alias layouts. Old DLLs and the
currently unsupported HIP extension report the capability absent, rather than
silently running a different norm. Existing operation offsets are unchanged.

The first extension build passes with zero warnings, **257 existing chain
checks** and **87 Dory chain checks**: exact results, independent offsets and
strides, in-place residuals, bounds/overflow/alias/epsilon guards and rejected
out-of-frame calls. `device-chain-extension.json`. A separate CPU-only C test
also verifies that legacy-size and incomplete operation tables never dispatch
Dory callbacks; it is part of `make dory-check` without a CUDA dependency.

The fallback loop counters were then widened to `size_t` to avoid signed
rollover for extremely wide valid buffers. Fixtures now include width 65536
and a bounded one-row width-1048576 case; an extended primitive/chain build is
active. The original 162-case evidence records its own original source hashes.

No complete resident forward path, engine speedup or rollout is claimed at
this checkpoint.

### Retained failed experiments

- The first profiler compile used stricter warnings than the repository's
  header-oriented warning policy and failed on inherited unused helpers /
  misleading indentation. Rebuilt with the **same warning policy as Makefile**
  plus `-Werror`: zero warnings.
- The first runtime probe omitted the Makefile's `_FILE_OFFSET_BITS=64`, so
  MinGW `fstat` rejected the >2 GB checkpoint. The GGUF existed and was
  unchanged. Rebuilding with the repository's large-file flag fixed it.
- QPC replaced the coarse Windows OpenMP timer before retaining the preferred
  performance baseline. Raw build/profiler/telemetry logs remain private.

## Reproduction

Build `c/tools/dory_profile.c` with the normal CUDA DLL host flags,
`-I c`, `c/backend_loader.c`, `_FILE_OFFSET_BITS=64`, and
`-ffp-contract=off`; use the qualified backend/runtime privately beside it.
Run:

```text
python c/tools/dory_profile_run.py --engine <profile-executable> \
  --model <original.gguf> --scratch <new-private-directory> \
  --out <structured-results.json> --context 256 --tokens 32
```

The runner records source/binary/checkpoint hashes and all four depth/cache
cases. Extended repeated runs, equivalent reference comparisons, TTFT/ITL
distributions, steady-state bandwidth/device-event profiles, hardware-informed
bounds, long contexts and agent latency remain outstanding.
## Cross-request prefix and hardware counters (2026-11-28)

Opt-in `DORY_PREFIX_REUSE=1`; original packed weights, four recurrent loops,
FP32 activations/KV, FP64 normalization/softmax sums and batch-8 prefill retained.
Counter-free protocol measurements alternate three fresh-process feature-off/on
groups, nine repeated requests per mode, with exact output and diagnostic
hit/miss checks. One short controlled prompt and four output tokens:

| Cache | First DATA off/on (ms) | Total off/on (ms) | After-first DATA off/on (ms) |
|---|---:|---:|---:|
| `per_loop` | 254.082 / 1.539 | 359.578 / 101.266 | 100.131 / 98.040 |
| `last_loop` | 631.920 / 1.028 | 734.003 / 106.319 | 101.636 / 101.896 |

Medians; not HTTP/network TTFT, tokenizer-level ITL, or a general agent
benchmark. Snapshot restores remain asynchronous on the existing stream, so
first DATA alone would hide deferred restore cost. Full timings and diagnostic
memory counts: `prefix-protocol-{per-loop,last-loop}.json`.
Long-window original-checkpoint state validation passes both modes with prompt
1,025/window 1,024; ring snapshots cost 576 MiB / 216 MiB respectively.
Global/history KV is retained in place, not duplicated.

After the user's driver-policy authorization, actual Nsight Compute counters
were collected for eight serial and eight prefill matrix launches. Strict
application replay, eight passes, no clock locking/cache flushing or concurrent
CUPTI activity plugin; every application's final-logit checksum matches its
trace-free baseline. Selected launches only, not whole-model traffic:

| Selected workload | Kernel time (us) | DRAM sustained elapsed (%) | SM throughput (%) | Active warps (%) | L2 hit (%) |
|---|---:|---:|---:|---:|---:|
| Serial `<1>` | 10.240–46.144 | 18.69–41.03 | 35.12–68.59 | 24.64–57.80 | 41.72–51.95 |
| Batch-8 `<4>` | 22.592–193.696 | 8.38–11.71 | 35.46–59.80 | 16.51–31.78 | 84.52–87.53 |

Eight serial matrices execute 3.20–22.47 million warp instructions each;
prefill matrices 9.29–69.16 million. High prefill cache hit rates alongside
low DRAM utilization do **not** support a simple bandwidth-saturation claim.
Investigate exact decoder specialization/instruction cost and resource
occupancy next, rather than retaining the already rejected row-reuse variants.
`exact-matrix-counters-{decode,prefill}.json`; reproducible collector
`c/tools/dory_ncu_run.py`. Uncontrolled clocks/caches can vary measurements;
replay timings must not replace trace-free throughput validation.
