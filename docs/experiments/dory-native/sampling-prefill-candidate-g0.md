# Sampling, prefill sizing and agent latency: G0

Date: 2026-11-28. Audited baseline:
`6b2aa2fb291ac47f486240e76bf2cf6378d6e8af`.
Investigation only: no production changes, GPU work, servers, installed changes,
commits or pushes. GPU and real agent measurements belong to the parent session.

## Decision

1. **Measure batch 16/32/64 against 8 on the current packed path first.**
   Existing full-checkpoint results support this experiment, not a default change.
   Include cancellation latency and scratch/residency, not just prompt tok/s.
2. **Do not replace the sampler with FlashInfer unchanged.** Its actual source
   supplies useful device algorithms, but not this engine's seed-to-token mapping,
   arithmetic, or nucleus tie semantics. Argmax is only a temperature-zero path.
3. **Profile CPU sampling separately before implementing device sampled decode.**
   The current ~34.6 tok/s is full-logit forward throughput, not sampled serving.
   No sampling-only timing or measured device-sampling speedup is claimed here.
4. The packed arena's ~378 MiB saving is a capacity opportunity, not evidence
   that sampling, larger batches, or agent turns become faster.

## Local source contract

| Path / symbols | Actual behavior relevant to a port |
| --- | --- |
| `c/inkling.c:4183–4248`, `sample_logits`, `apply_rep_penalty` | First-index max scan; temperature <=0 returns without RNG. Otherwise FP32 `expf((logit[i]-max)/temp)`, FP64 sum, full `qsort`, shortest sorted prefix reaching `top_p*sum`, FP64 cumulative draw with `>=`. Global xorshift state advances once per sampled token, with `(state>>11)/2^53` in [0,1). Comparator leaves equal probabilities equal: no promised token-id ordering across C libraries. |
| `c/qwen36_sample.h:23–86`, `serve_sample` | Same FP32 exponential/FP64 mass model; exponent buckets conservatively select a sortable candidate set for 0<top_p<1, with full-sort fallback if mass is insufficient. Probability-descending **then token-id** order. top_p=1 uses full sort. Draw is `((double)rand()/RAND_MAX)*kept`, including both endpoints; greedy consumes no RNG. |
| `c/qwen36.c`, serve call sites and `main` | Uses that header; process `srand` is initialized from `SEED` (or time/PID). Preserve draw count/order across ordinary, multiplexed and other sampling call sites, not just a single isolated request. |
| `c/dory_serve.h:5,108–111,132–167` | Shares Qwen header. Rejects logprobs, slot/pin/extensions; does not implement repetition penalties here. Counts the sampled EOS/end token before stopping, but does not emit it. Polls cancellation before chunks and before each sampled decode token. The first sampled token uses final prefill logits; subsequent forward calls follow emitted tokens. |
| `c/dory_cuda_resident.h:212–223` | Output projection and FP32 scaling remain required; then full FP32 logits D2H and host finite scan. For V=131072 this is 524288 bytes/head. A token-only device interface must replace both readback and finite validation, not merely add a reduction after the existing readback. |
| `c/openai_server.py:6536–6539,10825–10827` | Nonzero presence/frequency penalties are unsupported; API seed is accepted but discarded, not sent per request. API top-k sampling is rejected. Do not confuse routing top-k with sampling top-k or silently add a new API contract. |

Inkling applies its repeat penalty before sampling and logprob emission
(`c/inkling.c:4847–4850,5030–5033`). Repeated history entries can apply the
penalty repeatedly; a device bitset that penalizes each distinct token once
is not equivalent. Inkling-2 defaults to no repeat penalty because tool-call
syntax repeats declaration tokens. Qwen/Inkling logprob paths remain separate
from the sampled nucleus: port the actual `coli_logprob_tail` definition/order,
not an assumed logprob of the temperature/top-p-renormalized distribution.
Dory must keep rejecting logprobs until support is deliberately added elsewhere.
Inkling initializes its xorshift state by XOR with `SEED`, or with a time-derived
value (`c/inkling.c:5139–5141`). Dory's audited `dory*` sources contain no
`srand`/`SEED` initialization: sharing the sampler header does not imply sharing
Qwen's process-seeding setup. Preserve that distinction rather than claiming
the API already offers reproducible per-request seeds.

Precision is **source-led**, not “everything FP64”: inputs/activations/KV are
FP32; norm and attention denominator reductions use FP64. In
`c/dory_cuda_attention.cuh:9–24`, pointwise mode 1 computes FP32 scaled `g,u`,
then `(g/(1+expf(-g)))*u`; mode 2 computes `a/(1+expf(-(b*scale)))`, with explicit
rounded FP32 operations. Neither is a presumed FP64 gate. Sampling likewise
has FP32 probabilities and FP64 mass/CDF sums, not a double exponential.
Parallel FP64 reduction order still need not match a serial FP64 sum.

## Established device sampling: inspected implementation

FlashInfer Apache-2.0 source, pinned revision
`8b95baaf18fca504ec438732b5f4258d13aadf92`:
[include/flashinfer/sampling.cuh](https://github.com/flashinfer-ai/flashinfer/blob/8b95baaf18fca504ec438732b5f4258d13aadf92/include/flashinfer/sampling.cuh).
Read source, not just advertised performance; nothing vendored or executed.

* `SamplingTempStorage` (line 148), `DeterministicInclusiveSum` (193), and
  `DeviceSamplingFromProb` (587) use FP32 reductions/scans. “Deterministic”
  selects a deterministic device scan, not equivalence to the local FP64,
  sorted, serial CDF.
* `SamplingFromLogitsKernel` (750) adds Philox-generated Gumbel noise and takes
  a max. This is **stochastic sampling**, not plain argmax; it does not preserve
  local `rand()`/xorshift streams or inverse-CDF coupling for the same seed.
* `TopPSamplingFromProbKernel` (1000) initializes cuRAND Philox with
  seed/offset, samples against a probability threshold, and iteratively refines
  pivots using aggregate mass above each pivot (acceptance at 1104).
  It avoids full sorting but can draw multiple uniforms per output token.
* `TopKTopPSamplingFromProbKernel` (1227) illustrates joint device filtering;
  it is not authorization to introduce top-k support to Dory's API.
* Source also explicitly protects some FP32 operations from fast-math FTZ.
  Simply enabling fast math would therefore be an unjustified porting shortcut.

There is a **distribution-level tie mismatch**, in addition to RNG mismatch.
For four equal probabilities 0.25 and top_p=0.5, the local Qwen sorted-prefix
rule retains exactly the two lowest token IDs. FlashInfer's inspected top-p
acceptance sees mass strictly above the sampled probability equal to zero,
which is below 0.5, and can accept any of the four IDs. Thus passing a histogram
on non-tied peaked vectors is not enough. This is an analytic source example,
not a measured experiment.

## Minimal correctness-preserving candidate

### A. Cheap host baseline, before a device rewrite

Time the **actual** shared header on deterministic synthetic FP32 vectors
at Dory V=131072 and Qwen V=248320: flat/tied, peaked, broad-tail, near-cutoff,
top_p 0.3/0.9/0.99/1 and temperature 0/0.2/0.7/1/2. Use the actual Inkling
routine for Inkling, not an assumed alias. Exclude vector construction, warmup
and reseeding from timed regions; include current sampler allocations/scans.
Disable `COLI_LOGIT_DUMP`; retain only configuration, aggregates, source/build
hashes, draw counts and checksum, never vectors/prompts/token text.

Existing `c/tests/test_qwen36_sample.c` supplies a full-sort oracle, same-seed
multi-draw comparisons and tie/greedy tests. It is not a timing benchmark.
The historical `docs/experiments/qwen36-serve-sampler-2026-10-08/sample_bench.c`
consumes model logits and includes a whole engine: do not publish its raw inputs
or transfer old machine/model timings to Dory. The follow-up worktree helper
below times the actual header, not a Python reimplementation. Toolchain
availability is not a user blocker: the parent supplied the existing GCC and
Python absolute paths.

First optional optimization is reusable per-state CPU sampler scratch; this
removes allocation churn without changing arithmetic or RNG, but requires
explicit ownership/reentrancy and same-seed oracle testing. It still scans
full host logits and does not eliminate D2H.

### B. Token-only device route, after measurement/G0 approval

Reuse existing chain buffers, stream and versioned capability table. Keep
full-logit `dory_forward` as the oracle/debug interface; introduce an explicit
token-result route rather than silently changing its output contract.

* Preallocate probability/rank/sort scratch per state, sized from vocabulary,
  with checked bounds/admission and an explicit unsupported-capability error.
  Probability + `(float probability,int id)` rank alone cost about 1.5 MiB at
  V=131072; sort temporary storage and other scratch are additional.
* For temperature zero, implement first-index argmax with the existing NaN/
  infinity/error contract and no RNG advance. Return token plus validity status.
  This is the smallest device candidate, but its speedup cannot be claimed for
  sampled workloads.
* For nonzero temperature, retain host RNG ownership initially and pass one
  existing uniform to the device at the same logical point. Preserve endpoint
  conventions, global-stream ordering, cancellation and error draw behavior.
  Do not substitute Philox, consume draws on greedy, or reset state per turn.
* The simplest **reference algorithm** on device is matching FP32 probability
  construction, matching sort/tie policy, and matching FP64 mass/CDF walking.
  It may be slow. CUDA `expf` is not presumed bitwise equal to host `expf`;
  identical FP64 types alone do not fix reassociated sums. Start with a strict
  reference/serial mass-and-draw stage; require proof/tests before parallelizing
  it. Boundary uncertainty needs an explicit correct fallback, not a token guess.
* A later bucket/compact variant can borrow Qwen's conservative candidate
  selection and fallback; **fixed top-k truncation is not exact top-p**.
  top_p=1 and broad/tied vectors must work without assuming a small nucleus.
* Retain CPU full-logit fallback for existing logprob/debug modes only as an
  explicit supported route. A fallback must not consume a second RNG draw.
  Finite validation must remain even when logits no longer cross to the CPU.

These constraints make full sampled-device work medium/high cost: backend ABI,
scratch/resource admission, sort/exp/CDF equivalence, RNG boundary plumbing,
serving integration and regression gates. A greedy-only callback is lower
cost, but still needs error/cancellation/count validation. No production
sampler implementation is authorized by this note.

## Prefill sizing: evidence before predictions

`c/dory.h:529–557` batches only device `per_loop` without token-major tracing.
`last_loop` intentionally stays serial because recurrent KV aliases; larger
configured capacity does not authorize layer-major reordering in that mode.
`c/dory_cuda_resident.h` accepts `DORY_PREFILL_BATCH=1..128`.

Already measured, full original checkpoint, four loops/per_loop, capacity 256,
64 prompt positions, six alternating-order repetitions
(`gpu-linear-reference-qualified.json`, `STATUS.md:381–409`):

| Batch | Packed prompt tok/s | F32-linear prompt tok/s |
| --- | ---: | ---: |
| 8 | 94.6433 | 29.0707 |
| 16 | 103.0876 | 88.7672 |
| 64 | 111.5967 | 180.8913 |

Packed 16/64 are approximately +8.92%/+17.91% relative to that run's packed 8.
These are historical observations, **not predicted gains over today's 104**.
The F32-linear reference reports zero free VRAM after warmup/ROI; its crossover
is not an unconstrained resident ceiling or justification for changing weights.
The current arena study reports ~34.6 decode / ~104 batch-8 prefill with no
material arena speedup (`packed-weight-arena-performance.json`, summary).

Retest packed 8/16/32/64 in rotating order on the current build, then short and
long prompt continuations/ring wraps and prefix misses/hits. Validate complete
logit vectors, subsequent decode/KV, every recurrent depth and both cache modes.
No need to repeat a larger-batch last_loop speed hypothesis: retain it as the
serial semantic control. Larger rows cost reusable activation scratch and can
increase request cancellation delay because polling occurs between chunks.

Illustration **only**, holding prompt throughput at 104 tok/s: chunks of
8/16/64 represent about 77/154/615 ms of work. Actual cancellation also includes
queueing, host submission and outstanding stream work; headless chunk enqueue
time is not completed GPU work. Measure cancel-to-DONE and next-request recovery.
A time-bounded chunk policy may favor 16 over the largest-throughput batch.

## Latency fraction and hypothetical upper bounds

Let F be full-logit forward time (about 28.90 ms from 34.6 tok/s), S the **as-yet
unmeasured** CPU sampling time, D the avoidable portion of F (logit transfer,
finite scan, related waiting), and G new device sampling/result-read overhead.
For a comparable steady-state step:

`T_old = F + S; T_new = F - D + G; saving = S + D - G`.

The optimistic zero-cost-device upper bound is `(S+D)/(F+S)` of step latency,
not “all non-matvec time.” Matvec's ~84% share is of **kernel-active duration**,
not sampled API wall time. A logits-only read becomes a token-only read, but
the autoregressive host still needs a result/synchronization and tokenization/
streaming/stopping logic. Do not count overlapping launch/wait time twice.

Sensitivity, **assuming D=0 and G=0**, removing CPU sampling alone:

| Assumed S (ms), not measured | Maximum step-latency reduction |
| --- | ---: |
| 0.1 | 0.345% |
| 0.5 | 1.701% |
| 1.0 | 3.344% |
| 5.0 | 14.749% |

In this deliberately restricted illustration throughput only recovers toward
34.6 tok/s; eliminating actual D could exceed that. No defensible numerical
device-sampling bound exists yet without measuring S and D on the target path.
The full output projection and dominant decoder matrices are not eliminated.

For agent turns, use the parent-measured decomposition:

`turn = queue + tokenize/template + prefill(miss tokens) + sample/first emit
        + subsequent forward/sample/emit steps + tools/network + finalization`.

If sampling has fraction f of **whole-turn** latency, eliminating it entirely
has Amdahl speedup at most `1/(1-f)`. Tool time and prefix-hit/miss behavior can
dominate; teacher-forced tok/s is not agent latency. For N sampled tokens there
are normally N-1 subsequent forwards after final-prefill logits, not N; EOS,
stop-string buffering, cancellation and terminal accounting need separate
sampled/emitted/completion-token counts. Do not infer tokens from SSE chunks.

## Parent-owned measurement and acceptance gates

* First CPU-only S distribution, then serialized paired full API runs with
  stage timing; no concurrent GPU tests. Report p50/p95/p99 TTFT, completed ITL,
  turn wall time, exact sampled/emitted counts, stop reasons and memory deltas.
* Matrix: greedy and nonzero-temperature; top_p=1 and 0.9; prefix cold/hit/
  extension; short/long contexts; tool-free and actual tool-call turns; stop
  strings/EOS/length; cancel during prefill and decode; replay and recovery.
* Same-seed token sequence, RNG draw count/state and nucleus membership/CDF
  gates before performance. Include tied/cutoff-adjacent vectors, underflow,
  endpoint uniforms and invalid/nonfinite input rejection. Top-1 agreement
  alone says nothing about sampled-distribution equivalence.
* Preserve HTTP tools/parser behavior, logprob support/rejection, stopping,
  cancellation boundaries and process-wide seed compatibility. Do not add
  a permanent benchmark server or publish raw conversation/logit traces.

## Work performed / validation

Baseline HEAD and clean initial worktree verified. Read local source and the
pinned FlashInfer source; used PowerShell JSON parsing to verify the historical
batch summary and arithmetic above. No new benchmark results, GPU executions
or API tests. An initial Python arithmetic attempt hit the Windows Store alias;
the real interpreter is `C:\ProgramData\anaconda3\python.exe`. The compiler is
`C:\Users\giaco\AppData\Local\Temp\opencode\dory-tools\winlibs\mingw64\bin\gcc.exe`.
Neither requires installation or user action.

### Follow-up CPU helper: built, waiting for parent queue

Only in isolated worktree
`C:\Users\giaco\.local\share\opencode\worktree\572e73\dory-sampling-reference`:

* New `c/tools/dory_agent_path_sampling.c` includes the actual shared header.
  Nine cases: deterministic V=131072 flat/tied, peaked and broad vectors,
  each at greedy/top_p=0.9, temperature=0.7/top_p=0.9 and
  temperature=0.7/top_p=1. One warmup per case; 20 ms sampling-time target,
  adaptively 3–9 calls by default (caller-adjustable cap 1–31). This is a
  bounded screening probe, not a statistically strong tail-latency benchmark.
* Timed interval includes sampler allocation/scans/sort/draw, excludes vector
  creation, warmup, seeding, oracle checks and JSON. A one-increment RNG counter
  instruments the actual `rand()` call. Untimed checks compare against the
  header's full-sort routine (scalar first-max for greedy), RNG call count and
  post-call RNG state. The separately built existing
  `c/tests/test_qwen36_sample.c` supplies the independent regression oracle.
* Output is aggregate JSON: config/compiler, min/p50/p95/max/mean, sample/RNG
  counts and token checksum. No vectors, model access, raw tokens or logs.
  Adaptive call counts can differ between runs; compare checksums only for
  identical case/config/count. It does not measure D2H, HTTP or actual Inkling.
* Both executables build without diagnostics under GCC 16.2.0,
  `-O3 -std=c11 -ffp-contract=off -Wall -Wextra -Werror ... -lm`.
  `dory_agent_path_sampling.exe --help` passes. **Neither the timing workload
  nor the oracle regression has run**: sustained CPU work is held until the
  parent authorizes a slot outside its host-sensitive GPU measurements.

SHA-256 build identities (worktree artifacts, no binary publication):

| File | SHA-256 |
| --- | --- |
| `c/tools/dory_agent_path_sampling.c` | `a45d253c37353c8f0a1a881df690b5b47319b23edaae67d35026263b116b3943` |
| `c/qwen36_sample.h` | `8d6ce245aedbe5e218a2890f6398723b5e631833ebd406791b1733dd537f8153` |
| `c/argmax_first.h` | `db1da59ddda5ff1d41cbdd522135247a058145f75c6b90a9c0701f58e87a942d` |
| `c/tests/test_qwen36_sample.c` | `2bccb90d21244222234810628d2f6f90563743306c7ca3912d9de200d2b09451` |
| `c/tools/dory_agent_path_sampling.exe` | `4206866c76b96582835eab322a21ba1f482fd66bf7c10092fad217f258d38c12` |
| `c/tools/dory_agent_path_sampling_oracle.exe` | `9b7dacdd91868d9d109a6029f28766e95fa148c825b93f1edab041f73cc3cb13` |

Parent queue, once authorized, run from that worktree (not yet executed):

```powershell
& '.\c\tools\dory_agent_path_sampling_oracle.exe'
& '.\c\tools\dory_agent_path_sampling.exe' --run 9
```

The report alone is copied into main under explicit parent authorization.
Helper source/binaries remain isolated; no main production files change.
