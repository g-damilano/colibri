# G0: recurrent execution, KV and prefix candidate audit

2026-11-28. **Research/design only:** no implementation, builds, tests, servers or GPU work performed. External timings are reported measurements, not local projections.

## Identity and precision anchors

- Colibri source inspected at local HEAD **`6b2aa2fb291ac47f486240e76bf2cf6378d6e8af`** (`git rev-parse HEAD`). Local paths/line references below refer to that common baseline; no unverified remote URL is assigned to Colibri.
- InferMatrixLab main resolved through https://api.github.com/repos/InferMatrixLab/vllm-rlt/commits/main to **`4821d47cec92aa1d7d2ec4be5f589d19b2794ae3`**, author/committer timestamp 2026-11-24, “Merge pull request #214 … Inkling 2 Mini …”. All RLT code links below pin that SHA, not moving main. This is not ExactLoop's `66920da` baseline or its modified snapshot.
- **Precision correction:** Colibri `c/dory_cuda_attention.cuh:9–24` (`dory_point_kernel`) evaluates scaled SwiGLU and sigmoid gates with **FP32 `expf`, `__fadd_rn`, `__fdiv_rn`, `__fmul_rn`**. `dory_softmax_kernel:56–83` evaluates FP32 exponentials then sums them in **FP64**, casts the denominator to FP32 and divides in FP32. `c/dory_cuda_kernels.cuh` (`dory_cuda_norm_kernel`, `dory_cuda_residual_kernel`, `dory_cuda_sum`, `dory_cuda_inverse_norm`) sums FP32 squared products in FP64, with FP32 normalization/output arithmetic. Do not call all operations “FP64 gates” or replace their reference trees merely because input/output dtypes match.

## Actual pinned RLT execution

### Dory: ordinary Torch projections, explicit retained injection, no loop-skipping gate

[vllm_rlt/models/dory.py](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/models/dory.py)

- `DoryBackbone.__init__`: one physical `ModuleList`; stages store integer index ranges, not additional parameter copies.
- `DoryForCausalLM.prelude_prepared`: embedding plus input attention/MLP stage; returns concatenated `[hidden, hidden]`. `recurrent_prepared` splits state/injection, runs `justnorm(state + injection)`, all recurrent sublayers, final `justnorm`, then returns `[state, injection]`. Constant `-1e4` exit score is a scheduler compatibility value, **not a learned adaptive exit gate**.
- `DoryAttention.forward`: independent `nn.Linear` Q/K/V/gate projections, RoPE, FP32 `justnorm`/learned Q scaling; `_write_prepared(kv_layer_id, ...)` then `_attend_prepared(..., window=...)`, sigmoid gate, normalization, O projection. `DoryMLP.forward` similarly uses separate gate/up projections, scaled SiLU multiply, normalization and down projection.
- Thus this pinned implementation has **no Dory packed-Q5_K/Q6_K weight-reuse kernel**, no automatic cross-loop weight-tile residency and no evidence of a persistent recurrent GPU kernel. It reuses model parameter objects; each dependent loop still executes projections.
- `DoryConfig.num_kv_layers`, `attention_layer_ids`, `kv_layer_index` compact 72 physical sublayers to 36 attention layer identities; `kv_cache_layout` maps `per_loop→last_exited`, `last_loop→shared`. These are different model histories, not equal-output switches.

[vllm_rlt/worker/executor.py](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/worker/executor.py#L147-L244)

- `ModelRuntime.forward` loops over `batch.metadata`, calling `recurrent_prepared` or replaying one selected graph per loop. `prepare` explicitly avoids staging later loop inputs early into the same graph-private buffer, since they must be produced by the preceding loop.
- Fixed-depth execution can avoid *host result readback* between loops; it cannot compute later-loop states from the old state or hoist intermediate-layer outputs across a nonlinear recurrent block.
- [RecurrentGraphs.select/prepare_inputs/execute](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/worker/cuda_graph.py#L291-L419) owns shape-specific capture/replay and input staging. `_cache_full` warns and selects eager execution for unseen keys after the budget, rather than demonstrating ExactLoop's LRU implementation.

### Depth cache indexing and genuinely reserved bytes

[vllm_rlt/core/kv_cache_manager.py](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/core/kv_cache_manager.py)

- `KVCacheManager.__init__`: K/V shape **`[num_blocks, num_layers, block_size, num_kv_heads, head_dim]`**; `storage_depths=max_loops` for LAST_EXITED, one for SHARED.
- `required_blocks` multiplies pages by storage depths. `allocate` creates one table per depth; `_plane(depth)` returns depth or zero. **Every physical page still holds all `num_layers`, including boundary layer slots at deeper planes that never write.** Passing `recurrent_layers` limits exit copies/bookkeeping, not physical page shape.
- `exit_written`, `_require_exit_written`, `finalize_token` and `_record_finalized` consider only recurrent layers; fixed full-depth Dory has no missing deeper states to copy.
- [MetadataBuilder._write_addresses/build](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/worker/metadata.py#L214-L374): block=`allocation.block_tables[_plane(depth)][position // block_size]`, offset=`position % block_size`. Layer index is then applied inside the block by the writer/attention. Depth is a cache namespace, not another weight set.
- `_require_live_batch` rejects owner mismatch/stale request allocation; `_require_prefix` rejects incomplete contiguous written coverage. Sparse writes cannot silently claim initialized history.
- `publish_prefix` requires **every layer of every plane** written, and leaves the final prompt token uncached because no hidden/logit state is retained. [StageEngine.__init__](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/engine/stage_engine.py#L65-L74) explicitly rejects prefix caching for boundary-KV models, including Dory/Huginn. Generic prefix support is not Dory prefix support.

For released Dory with L loops, live attention histories are **`8 + 20L + 8 = 16 + 20L`**. Pinned RLT reserves `36L` layer-depth slots per logical page:

| L | Live slots | RLT reserved slots | Dead boundary slots | Fraction of RLT slot storage dead |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 36 | 36 | 0 | 0% |
| 2 | 56 | 72 | 16 | 22.2% |
| 4 | 96 | 144 | 48 | 33.3% |

This is an external implementation weakness, **not a new Colibri optimization**. It also explains why RLT's “boundary layers only at depth zero” model statement must not be interpreted as compact physical storage.

### Actual Dory attention kernels: FP32 online softmax, not Colibri's exact tree

[vllm_rlt/kernels/triton_attention.py](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/kernels/triton_attention.py)

- `paged_attention`, `_paged_attention_kernel`, `_paged_attention_merge_kernel`: **16 fixed context splits**, tiled online softmax, FP32 partial maxima/normalizers/value accumulators, then merge. Partition depends on each row's length, not other rows. Block IDs widen to int64 **before stride multiplication**, avoiding >2³¹-element address overflow.
- `WINDOW` clamps visible history to the last window; **out-of-window storage is not reclaimed**. Dory writes via the cache manager before attention.
- `_paged_prefill_kernel` uses `tl.dot` for QK and PV, casts softmax weights to the V dtype and optionally compensates a residual. This changes reduction/rounding even with FP32 storage.
- `_attend_prepared` rejects unsupported packed sliding-window execution; `_attend_windowed` rejects a backend without sliding-window capability instead of silently attending full history.
- These are useful parallelization/addressing references, not drop-in exact kernels: a split-KV merge reorders both softmax and PV compared with Colibri's global softmax FP64 sum and serial FP32 value accumulation. No claim of bitwise equivalence to Colibri follows.

### Other actual model paths: what can and cannot transfer

| Pinned code | Important functions and mechanism | Dory limitation |
| --- | --- | --- |
| [models/ouro.py](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/models/ouro.py#L154-L295) | `OuroAttention.forward`: separate Q/K/V then prepared write/attention. `OuroMLP.forward`: separate gate/up plus `silu_and_mul`. `recurrent_prepared`: shared 24-layer core, final norm **inside recurrence**, optional learned `early_exit_gate`; prelude/coda only embedding/head | No attention-bearing boundary cache or retained injection. Early-exit scheduling savings cannot be assumed for fixed-depth Dory |
| [models/nanbeige.py](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/models/nanbeige.py) | `NanbeigeAttention.forward`, `NanbeigeDecoderLayer.forward`, `recurrent_prepared`: 22-layer shared core, residual/norm path, loop-final norm unless `skip_loop_final_norm`, constant `-1e4` score; prelude embedding/coda head | Fixed-loop identity (default two) is code-supported, not proof of faster scheduling; config validation rejects unsupported act/RoPE scaling/tied embeddings. No inspected matched Nanbeige timing |
| [models/huginn.py](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/models/huginn.py) | `HuginnAttention.forward`: packed Wqkv, adjacent-pair RoPE; `prelude_prepared`: attention boundary then per-request truncated-normal random state; `recurrent_prepared`: linear adapter of state+injection and four shared blocks; `coda_prepared`: attention boundary and tied head | 2/4/2 boundaries, default 32 loops, RNG/order issue absent from deterministic Dory. Constant gate, no native self-speculation capability flag. RLT boundary guards reject async/speculation. ExactLoop noise changes are not a Dory gain |

## Local audit: already implemented, not candidates to rediscover

`c/dory.h:285–295` (`dory_physical`, `dory_cache_slot`): recurrent virtual indices map to physical weights; per-loop histories retain virtual identity; last-loop recurrent histories alias physical indices. Input/output virtual stages occur **once**, outside recurrence.

`dory_state_init:349–360` allocates CPU KV only when physical pattern is attention, and skips an already allocated alias. Its pointer arrays span virtual sublayers but null MLP entries do not consume KV tensors. CPU sliding histories use full capacity; this differs from GPU rings, but freeing CPU historical positions could alter snapshot/debug expectations and is not a singleton GPU gain.

`c/dory_cuda_resident.h:93–100` (`dory_device_init`) likewise skips MLPs and allocated aliases. Sliding capacity is **`min(window, state_capacity)`**, full attention is state capacity. Only actual live attention histories consume device K/V.

For released pattern, 3/4 attention layers are sliding: per-loop GPU K/V bytes are

`2 * sizeof(float) * nk * hd * [(12 + 15L) * min(C, W) + (4 + 5L) * C]`.

At `nk=4`, `hd=256`, `C=8192`, `W=1024`: **1.203125 GiB at L2**, **2.0625 GiB at L4**, excluding prefix snapshots and scratch. These are source-derived allocation examples, not measurements of an unspecified running configuration. **No redundant boundary-depth KV allocation was found in the inspected Colibri path.** Null metadata array entries are not the hundreds of MiB/GiB dead-slot issue from RLT/ExactLoop.

`dory_device_init:102–135` uploads physical weights and precomputed scales once. `dory_device_forward_rows:175–209` traverses virtual executions and reuses those physical objects. The repeated recurrent projection reads are **required work on new states**, not duplicate uploads. No trivial removal of an entire boundary stage or loop is exact.

`dory_device_forward_rows:167–168` rejects multirow `last_loop` and trace schedules; `dory_prefill_chunk_size` keeps them serial. In per-loop mode, the existing prefill batches shared-weight projections across prompt tokens, then performs position-ordered attention. Proposal to “batch recurrent prompt tokens” must beat this existing path, not scalar prefill from another engine.

### Prefix checkpoint is already richer than pinned RLT's Dory support

`c/dory_prefix.h`:

- `dory_prefix_key`: model/device/weight identities, geometry, loop/cache/window/RoPE constants and batch-row policy.
- `dory_prefix_save`: requires complete prompt at current position and complete logits; saves tokens, hidden and logits. For GPU sliding rings that can be overwritten, snapshots only occupied rows and copies **each aliased slot once**. Global history remains in place.
- `dory_prefix_prepare`: full saved-prefix match only; exact/longer prompt restores hidden/logits and dirty rings. A shorter prefix, changed key, trace request or token mismatch resets conservatively. Invalid device state/restore error fails, with no fallback.
- It is **single-owner, single-entry**, not a multi-user paged prefix pool or a general arbitrary-position rollback API. Prefix reuse accelerates repeated prompt processing, not steady-state decode; compare it enabled against enabled.

## Verification/rollback feasibility gate: keep speculation deferred

[worker/speculative.py](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/worker/speculative.py):

- `_submit_round`: draft first d loops, retain intermediate states, verify with remaining `T-d` loops for candidate rows, then target CODA. `_collect_round`/`greedy_accept` emit target prefix through first mismatch plus correction, or bonus. `rejection_sample` uses actual normalized target/proposal distributions; zero proposal mass and invalid residual mass fail rather than silently sample differently.
- Dory PRELUDE depends only on tokens, so accepted candidate's input boundary KV can be reused. CODA depends on depth: target CODA **must overwrite draft CODA before later target rows attend**. `_submit_pipeline` prepares depth-zero boundary metadata and ordered positions; pipeline requires greedy sampling.
- `submit` synchronizes failed CUDA submissions before draining; request generations, pending flags and stream completion protect retained state. `snapshot_pipeline` rejects pending submissions.
- [Scheduler.update_from_output](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/core/scheduler.py#L1520-L1558) records only committed tokens, checks GPU frontier agreement and applies `truncate_suffix` to synchronous results. It never truncates an async next round already writing.
- `KVCacheManager.truncate_suffix` invalidates all planes/layers above frontier **after suffix users complete**, retains pages, rejects live transfer leases and shared-prefix pages. This is enough for its append-only pages: suffix writes did not overwrite older committed bytes.
- [StageEngine.__init__ guards](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/vllm_rlt/engine/stage_engine.py#L153-L214): Dory boundary speculation requires synchronous eager, per-loop LAST_EXITED, no preemption; target loops must equal full model depth; unsupported mixed work rejected. Pipeline requires draft depth dividing target depth and greedy sampling.
- [tests/test_dory_speculative.py](https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/tests/test_dory_speculative.py): `test_block_commits_through_each_rejection_position`, `assert_committed_kv_is_the_target_history`, forced acceptance, EOS/limits/cancellation/failure, seeded sampling and distribution tests identify the required contracts. Inspected test text, **not executed here**.

**Local blocker:** Colibri sliding writes use absolute position modulo ring capacity (`dory_scores_kernel` and fused attention). Drafting past the committed frontier can overwrite an older key/value still needed when a candidate is rejected. Merely decrementing `position` or hiding suffix length **does not restore these bytes**. Current prefix checkpoint restores one saved prompt, not every speculative round frontier. Need paired design of a bounded overwritten-ring undo log/snapshot, all per-loop and boundary slots, in-flight hidden/injection state and target CODA ordering, before any implementation.

API blocker: `c/dory_serve.h` samples through shared `serve_sample`, checks controls before tokens, and emits/flushes committed output. Existing `cmd.logprobs` is explicitly rejected, not an implemented promise. A speculative design must preserve supported temperature/top-p, EOS/end tokens, cancellation, output/context limits, streaming and tool-gateway behavior. The external greedy pipeline does not prove this. Sampling exact *distribution* and identical RNG replay are different acceptance criteria; parent must choose explicitly without silently changing seeded behavior.

## Ranking, cost and next discriminating checks

Cost estimates below are qualitative engineering scope, not promised speedups. No action authorizes a GPU run outside the parent's serial queue.

| Rank | Mechanism | Exact fixed-depth singleton? | Local status / likely cost | External gain dependency / next cheap discriminator |
| --- | --- | --- | --- | --- |
| 1 | Shared packed-weight multirow/projection execution; reuse physical matrix/input data without changing row arithmetic | Yes for independent prompt rows/projections; later loops of same token remain dependent | Existing per-loop batched prefill and physical weight arena; incremental kernel work medium, whole-layer persistent kernel high | RLT Dory only uses `nn.Linear`; NVFP4 example is not Q5/Q6. **First inspect existing matrix counters/bytes at rows 1 and configured prefill rows**, whether launch/input overhead or weight streaming dominates; hand parent a single paired matrix probe only if needed |
| 2 | Remove remaining host loop/sublayer launch gaps, capture stable singleton schedule | Yes, if addresses/position and command semantics remain correct | Local traversal already has **no per-loop `cc_read`/`cc_finish`** except trace/timing diagnostics; graph feasibility medium/high across backend queue and changing ring offsets | RLT 3–5x graph gains remove Python/eager overhead. ExactLoop whole-loop fusion gave 0.99x Ouro B1. **Read existing trace gaps and count submits/readbacks before proposing capture**; no presumed matrix-time reduction |
| 3 | Exact attention load reuse/fusion without changing dot/softmax/value trees | Potentially, unlike importing online split-KV | Existing local short-context fused kernel; further GQA K/V staging medium/high and shared-memory pressure risk | RLT split-KV addresses low parallelism but changes arithmetic. **Inspect existing attention bucket vs context and fused dispatch thresholds**; compare required live range/counts at W−1/W/W+1 on paper before one parent-queued matched kernel probe |
| 4 | More prefix reuse | Yes for supported identical-prefix schedule | Already full saved-prefix reuse; broader multi-entry/arbitrary-prefix design high, correctness/VRAM tradeoff | External session gains require repeated prefixes/cache capacity. **Read existing prefix hit/snapshot-byte reports** and whether real requests extend the same checkpoint; zero expected decode-only gain |
| Deferred | Per-loop full-target verified block/pipeline self-speculation | Potentially amortizes weight reads even at C1; not yet established exact for local API/cache | **High**, paired ring rollback + CODA/history + retained states + sampler/control contracts first | External RLT gains from synchronous eager baseline and BF16 shape differences; NVFP4 wavefront uses other arithmetic, shared mode approximate. **Next is source-only rollback/commit state-transition table, not speculation code or throughput run** |
| Concurrency-only | CDB/refill/mixed-depth request batches, paged multi-owner prefix | Multiple independent requests can reuse weights; no extra ready exact rows at singleton decode | High scheduler/state/API rewrite; not required by current singleton objective | CDB 1.3–1.5x uses early exits/queued work. Fixed depth retains 95–99% of CB throughput. **Establish actual concurrent request demand/admission contract first** |
| Reject as local optimization | Dead MLP/boundary-depth compaction; changing per-loop→last-loop, FP8 KV, fewer loops, shorter context | First is already done; others change contract | No live-slot compaction opportunity found; precision/cache-semantic changes inadmissible | External packing gains are not portable; next cheap check is deterministic slot/byte accounting from current geometry, not GPU timing |

At the task-provided 84% active-GPU matrix share, nonmatrix elimination caps active-GPU speedup at **1.19x**; attention alone is a subset. This does not cap host-gap savings. The only structural singleton weight-read reduction beyond existing prompt batching appears to require verified in-flight tokens; **not ready for implementation until rollback/API feasibility is paired and approved**.

### Suggested immediate G0 deliverable to parent

Use already collected reports to make a six-row ledger: **physical packed weight reads; host scheduling gaps; attention live bytes; depth/boundary live slots; prefix hit/restore cost; hypothetical speculative overwritten slots**. First five mostly distinguish “already implemented” from measurable headroom. For the sixth, analytically walk one token beyond a full ring and force rejection at every candidate position, including target CODA overwrites; enumerate exactly which pre-round bytes/hidden/RNG/control state must survive. This is the cheapest discriminator and requires **no GPU or production changes**.
