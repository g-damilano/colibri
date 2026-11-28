# Source-led optimization and transfer landscape

Snapshot: 2026-11-28; source base `ab96adbff95aadfbdae20989ae599dfa5038c948`.
`git diff 1af3c5d520790325569f32a3d5819bd95fb7194b ab96adbff95aadfbdae20989ae599dfa5038c948 -- c`
is empty. Main source was inspected directly; isolated candidates are not main.
This is a static reuse map, **not a cross-model sampling campaign or promotion**.
Machine-readable identities, dependencies, conditional priors and future minimal
matched plans are in [TRANSFER_REGISTRY.json](TRANSFER_REGISTRY.json).

## Ownership and truth boundary

- Parent owns process definitions, CALR_ROUTE/RVR semantics, experiment admission,
  GPU serialization, builds, preservation decisions, streak accounting,
  publication and default promotion. This document supplies evidence inputs,
  not a competing process or a claim that new governance files already exist.
- Packed prefill, serial packed decode and CPU radix are qualified **opt-ins**.
  Main selectors remain off unless explicitly enabled. A separate-worktree
  default-packed candidate build is in progress per parent handoff; it is not
  main source or completed evidence.
- Q-norm→scale standalone: **280 complete-buffer bitwise + 24 invalid cases,
  1,874,472 checks passed** (`q-norm-scale-g1-gpu.json`). Optional-ABI integrated
  source subsequently built and passed actual-DLL/full-model G1:
  1,878,978 actual-chain checks and eight short/wrapped bitwise pairs.
  Initial G2+0.37%/+1.83% is exploratory, not performance acceptance;
  NO_CHANGE retained, G3–G5 deferred. Not enabled in main or installed.
  See`q-norm-scale-integrated-decision.md` for timing/monitor limitations.
- No recipient inference, compilation, benchmarks, GPU runs or downloads were
  performed for this landscape. Reference review is reused, not restarted.

## What the source actually executes

**Shared backend does not imply shared dispatch.** `backend_cuda.cu`'s
`bd_tensor_gemv` reads `GQ_EXACT=1` or `COLI_CUDA_BD_FLOAT=1` once; exact mode
bypasses integer MMQ and nonexact large-row GEMM. `cuda_bd.cuh` then selects:

| Condition inside float dispatch | Path / effect |
|---|---|
| fmt113/114, effective `nr>1`, STATIC not `0`, PACKED=`1` | packed Q5_K/Q6_K multirow decoder |
| fmt113/114, `nr>1`, STATIC not `0`, PACKED absent/off | retained format-specialized multirow reference |
| effective `nr=1`, fmt113/114, PACKED_DECODE=`1` | serial packed decoder, independently of STATIC |
| other float formats or selectors | retained generic float path; no packed-candidate gain implied |
| nonexact K-quants | integer GEMV/MMQ or large-row GEMM may intercept before float dispatch |

Here fmt=`100+ggml_type`; Q5_K=113, Q6_K=114, BF16=130, native F32=0.
`nr` is bounded by row count and shared-memory feasibility: S>1 alone does
not prove multirow specialization. Startup selectors are cached; use separate
processes for future off/on checks. Norms and gates have separate model ops;
generic `cc_norm` is **not** `cc_dory_norm`.

Dory CUDA additionally requires `GQ_EXACT=1` (`dory_cuda_enable`). Resident
execution and arena have their own explicit opt-ins/capability checks. Stored
Q5/Q6 bytes, FP32 activations/KV, FP64 normalization/softmax sums, FP32
`expf`/explicit-rounding gate formulas, full depth, cache semantics and API
behavior remain the preservation boundary. “FP64 gates” is inaccurate.

## Static recipient dispatch map (no recipient runs)

Registry routing is `c/family_registry.py`: families `inkling`, `qwen36`,
`qwen38` and `dory` select distinct engine artifacts and gateway/CLI adapters.
These are engine families, not interchangeable model aliases. Config-derived
dimensions below are **not measured installed recipient inventories**.

| Recipient | Actual shared route / eligible surface | Exclusions and adaptation |
|---|---|---|
| Inkling-2 / Mini | `inkling.c` → `inkling2_cuchain.h`; `ink2cc_mat` reuses W.cut or uploads F32=0, BF16=130, GGUF=`100+type` (undoes row16 interleave); attention projections and head use `cc_matmul` → shared backend | `COLI_CUDA_CHAIN` 1 on/2 prompt-only/0 off; unset enables loop Mini only with capabilities. `ink2cc_geometry_ok`: x2, hd1..256, H%KV=0, d_rel1..64, conv1..9, sparse/no shared experts and block limit. Q5/Q6 float route needs exact selector; BF16/F32/other quants miss specialization. Routed experts use separate `cc_moe`/tier paths, not proof of packed-float eligibility. |
| Qwen3.6 engine family | `qwen36.c` → `qwen36_cuda_chain.h`; `q36cc_setup` takes tier dense, DeltaNet and head tensors on one device; Q/K/V/O/shared-MLP/head use `cc_matmul`; tier `qt_dense_init_fmt` preserves format tags | Chain normally on, but capability/placement/qpack/PILOT can decline. int8 fmt1 misses Q5/Q6. GGUF 113/114 plus exact selector can reach float candidate. Host expert work/crossings, DeltaNet state and model-specific recovery remain; do not transplant Dory cache rules. `qwen36_sample.h` **is already shared** with Dory. |
| Qwen3.8 engine family | `qwen38_core.h` → `qwen38_cuda_chain.h`; `q38cc_t` uses tier tensor or uploads int8=1, GGUF format, BF16 expanded to F32=0; Q/K/V/index/DeltaNet/shared-MLP/head call shared matrix APIs | `q38cc_env_on`: explicit chain1, or GGUF when unset; single-device placement. Mixed formats, fused GLU/hyper-mix/PLE BF16 routes need separate audit. QSA/index, host pool and MTP/rollback are not Dory recurrence. Its **private sampler**, despite the name `serve_sample`, does not include the shared radix sorter. |

Inkling config validation derives D, layer-specific H/KV/hd and local/global
pattern; Mini state count is `layers+(passes-1)*(core_end-core_start)`.
`ink_wl`/`ink_sl` map physical weights/state; gate messages and convolution
state are additional obligations. Qwen3.6 planner requires `layer_types`,
KV heads/hd and DeltaNet geometry where present; Qwen3.8 planner uses its
own hyperconnection/QSA/PLE/DeltaNet geometry. Missing real tensor-format,
shape, offload and capability inventories remain **unknown**. No family-wide
eligible fraction or numeric speed estimate is invented.

### High-value non-transfer findings

1. Dory and Qwen3.6 already compile the same radix sorter; future work is
   matched qualification/selector attribution, not copying another sampler.
   Greedy bypasses sorting; nucleus often sorts a small subset.
2. Inkling `sample_logits` uses a probability-only qsort comparator and
   `rng_next`; its tie/RNG contract differs from probability+ID/libc `rand`
   in `qwen36_sample.h`. A blind replacement changes seeded behavior.
3. Qwen3.8 full-distribution sampling walks token-ID order **without sorting**.
   Replacing it with sorted Dory CDF changes RNG-to-token mapping; “same
   distribution” is not identical seeded replay. Radix is not currently wired.
4. Shared `coli_cuda_tensor_upload_at` supports borrowed arenas, but Qwen tier
   already uses it. Dory's allocation saving is not a new tier saving.
5. Inkling norms use generic `cc_norm`, and its Q/K preprocessing is not
   Dory's post-RoPE justnorm→head-scale sequence. Q-norm→scale code is a
   conditional arithmetic recipe, not an already routed shared optimization.

## Mechanisms, interactions and failures

IDs are stable registry keys. Dory numbers below are historical **local**
observations in their stated comparisons, never recipient predictions.

| ID | Layer / reusable code | Evidence and decision |
|---|---|---|
| M01 | Shared packed multirow decoder: `bdf_decode_packed`, `bd_gemv_f_packed_k`, `bd_gemv_f_launch` | G2 +31.17% short/+22.49% long; qualified opt-in. Depends on exact113/114/effective multirow. Batch32 adds14–19% in decoder×batch DoE; keep batch8 policy unchanged pending cancellation/agent tradeoffs. |
| M02 | Shared serial packed decoder, same extractor | G2 +26.49%/+19.12%; qualified opt-in. Instruction ratios0.311–0.370 and registers64→48/46 support work elimination, not a universal bandwidth speedup. Complementary to M01, not additive gains on the same operation. |
| M03 | Shared sampler sorter `sample_prob_sort` | New-prompt full-sort +43.11%/+28.59% native serving; nucleus +0.51%/+1.12%, no broad gain. Default off. Decoder×sampler interaction is measured only in Dory's native gateway, not HTTP/OpenCode agent latency. |
| M04 | Shared borrowed tensor API + Dory-owned arena planner | +396,361,728 free VRAM bytes; throughput effectively unchanged. Metadata/lifetime adaptation, descriptor-before-arena destruction and no fallback mandatory. Already present in Qwen tier; Inkling migration already avoids duplicate BF16 weights. |
| M05 | Norm/point infrastructure, Dory arithmetic-specific epilogue | Standalone Q-norm→scale correctness passed; isolated optional-ABI integration unbuilt. Removes one launch per virtual attention layer per **batch**, not per row. Norm/tree/rounding/scales and ABI failure statuses must survive. Performance unknown. |
| M06 | Dory physical→virtual execution / live cache namespace | `dory_physical`, `dory_cache_slot`, `dory_device_forward_rows`; retained. Repeated physical weight use is new-state computation, not duplicate upload. No loop skipping or early-exit gain inferred. |
| M07 | Dory prefix checkpoint/ring restoration | `dory_prefix_key/save/prepare`; retained single-owner saved-prefix reuse. Not an arbitrary rollback pool; decode-only expected benefit zero. |
| M08 | Bounded Dory attention | Retained short fusion historical +6.70% decode/+11.05% batch8 prefill. Unrestricted fusion −10.90%/−45.57% prefill at256/1025: rejected. Generic split/online softmax changes reduction tree. |
| M09 | Grouped projection prototype | G1 bitwise passed; G2 **−6.64%/−5.38%**, all paired contrasts negative despite384 fewer ops/token. Rejected/closed; old-decoder grouping+format folding was not incremental serial-packed attribution. Reuse failure/ABI lessons, not implementation as a proposed winner. |
| M10 | CUDA Graph orchestration | Deferred:1936–2128 nodes and **289–481 mutable node updates/token** in archived L4 geometry. `cc_begin/submit` are not graph capture. Shared lifetime/device-parameter design would be required. |
| M11 | BF16 head residual | One capture94.18% DRAM/8.23% SM, ~4% short traced decode. Arithmetic-only tuning closed/deprioritized; different representation/IO proposal requires new evidence. BF16 stored weights are not permission to round all activations. |
| M12 | Representation/SIMT or tensor-core research | Original Q5/Q6 strict kernels reusable conditionally. llama Q8 activations, CUTLASS3×TF32 omitted product, SM100a BF16x9 and SM120 NVFP4 are not strict drop-ins. Full unconstrained F32 ceiling unknown. |

Grouped failure families: **F01 arithmetic/semantic mismatch** (low precision,
CDF/RNG changes, cache alias changes); **F02 resource/traffic regression**
(activation-sum cache −15.0% decode/−5.9% prefill; half-shared −9.05% prefill;
global row/input tuning); **F03 orchestration/lifetime** (graph updates,
capture budget, stream ownership); **F04 attribution/provenance**
(wrong executable in invalid radix screen, offset-misaligned counter sample,
stale host builds); **F05 workload non-transfer** (expert contention, nucleus,
concurrency/early exits versus fixed-depth singleton); **F06 state rollback**
(sliding-ring overwrite and target CODA ownership).

## Checkpoint and recurrence accounting (not generic backend gains)

`inventory.json` pins Dory Q5_K_M checkpoint SHA
`96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0`.
Validated metadata: D2560/F7168/H16/KV4/hd256,72 physical attention/MLP
sublayers,16 input/40 recurrent/16 output,4 loops, window1024.
Tensor geometry from `dory_load`: Q/gate `[4096,2560]`, K/V`[1024,2560]`,
O`[2560,4096]`; FFN gate/up`[7168,2560]`, down`[2560,7168]`
(notation `[output,input]`; GGUF ne is input-first).
Q scale4096, residual alpha2560, output scale vocab; vector values are not
implicit matrix scalars. Shapes/formats are validated, all tensors consumed.

Live attention slots are `16+20L` in per_loop,36 in last_loop; L4 gives96
versus36. Last-loop aliasing **changes history/predictions** and multirow
last-loop remains serial. GPU rings allocate only live attention slots:
`8*nk*hd*((12+15L)*min(C,W)+(4+5L)*C)` bytes in per_loop.
This already avoids dead MLP/boundary planes. At L4/C8192/W1024,
2.0625GiB is a source-derived example, not newly measured capacity.

No native free recurrence multiplier: independent prompt rows already share
weights in per_loop batching; later loops of one token depend on new states.
Full-target speculation is deferred until overwritten ring bytes, all loop
and boundary KV, hidden/injection/RNG/control state and target CODA overwrite
can be restored/committed correctly. Decrementing a frontier is insufficient.

## Pinned reference inputs, not another literature sweep

| Evidence report | Pinned source identity / bounded contribution |
|---|---|
| `reference-inkling-findings.md` | local6b2aa2fb291ac47f486240e76bf2cf6378d6e8af; resident frames/migration already transferred; Small expert contention erased dense gains |
| `reference-kernel-findings.md` | llama.cpp2881150433e320c3167fd54745d37b993863da2c; shape/format dispatch and real graph lifecycle, not portable Q8 arithmetic/5090 thresholds |
| same | CUTLASS5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee; scheduling/representation constraints, no local timings |
| `reference-recurrent-findings.md` | llama Dory8481bd0fde646c3f0423cd09320fe9b85b5fb0a5; physical/virtual cache and GPU scale-placement failure, not3.11× budget for already resident scales |
| same | vLLM Dory75fc05a53a366068f534a61ab3ee6b50485419f2; QKV/gate-up grouping and shape mapping; FP32 rather than FP64 norm sums |
| `recurrent-cache-candidate-g0.md` | vllm-rlt4821d47cec92aa1d7d2ec4be5f589d19b2794ae3; Ouro/Dory prepared loops, KV ownership, speculation guards; RLT boundary Dory prefix rejected, no original Q5/Q6 kernel |
| `reference-recurrent-findings.md` | ExactLoop arXiv2611.05150v1 (Ouro/Huginn; underlying66920da); exact fusion/tree discipline and negative cases, no verified public artifact URL/full raw campaign |

External headline gains remain coupled to different hardware, precision,
batch/concurrency, modified snapshots or incomplete output equality.
References inform conditional directions and obligations, not local results.

## Source → obligations → output IDs

These are trace inputs for the parent's R1–R9 obligations, **not new gate
definitions**. Output IDs refer to this file's sections/registry records;
no nonexistent governance-document links are asserted.

| Obligation | Actual source/evidence input | Output ID / remaining owner action |
|---|---|---|
| R1 preservation | dory.h, dory_cuda_kernels.cuh, dory_cuda_attention.cuh, sampler comparator/RNG | O01 dispatch boundary; M01–M08; parent preservation classification |
| R2 performance | matrix-packed G2/DoE, serial counters, radix confirmations, grouped G2, head counters | O02 mechanism table; scope-matched observations, no summed overlaps |
| R3 DoE | SEQUENTIAL_DOE.md, matrix-packed-batch-doe.json | O03 registry minimal plans/interactions; only parent may admit experiments |
| R4 proof | standalone QNS JSON, combined G4/frozen G5 source identities, registry selectors | O04 evidence records and unbuilt distinction; no inherited full-model claim |
| R5 publication | STATUS.md revision/audit record, relative evidence paths | O05 pinned reference/commit index; this handoff is not publication/remote verification |
| R6 deferred transfer | recipient source maps and negative-transfer flags | O06 static recipient maps/conditional priors; no recipient runs |
| R7 representation | packed formats, F32 diagnostic scope, CUTLASS incompatibilities | O07 M12 feasibility/unknown ceiling; no precision shortcut |
| R8 streak assurance | rejected grouped/half-shared trials, invalid radix attribution, skips | O08 failure groups and dated snapshot; parent streak count unknown, no “all passed” closure |
| R9 closure | STATUS.md outstanding limits and this snapshot | O09 unknowns below; closure deferred to parent |

## Unknowns, savings and stop boundary

- **Unknown:** unconstrained full-F32 hardware ceiling; Linux portability;
  other GPUs; unrun/skipped suites (806 remaining skips in frozen combined
  evidence); actual HTTP/OpenCode complete-agent TTFT/ITL/latency; integrated
  QNS performance/correctness; separate candidate default-build result.
- Recipient tensor inventory, exact eligible-time share, shape/resource
  thresholds, real workload distribution, end-to-end gains and prediction
  error remain unknown. Registry `prediction_error` is null until a matched
  admitted run exists. Negative outcomes are not censored.
- Cold-start savings from reusing source maps, primitive oracles and rejected
  neighbors are **ESTIMATED qualitative engineering savings only**. No hours,
  GPU tokens, inference runs or speedup savings were measured. This static
  task ran zero recipient inference; that is not a measured avoided-run count.
- Use static dispatch exclusions first. Future qualification, if authorized,
  starts with the smallest exact-path/shape primitive and existing oracle;
  only promising candidates need matched short/long serving checks. Do not
  sample models just to fill a transfer matrix.
