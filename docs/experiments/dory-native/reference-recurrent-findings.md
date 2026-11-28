# Recurrent inference references: evidence and strict Dory applicability

Research date: 2026-11-28. Source inspection only; no code changes, GPU runs, or reproduction of external measurements. Numbers below are source-reported, not independently validated.

## Decision summary

For one RTX 5080 request with packed Q5_K/Q6_K weights, FP32 activations/KV, FP64 normalization/softmax sums and **FP32 `expf` gates**, the strongest references support **packed-weight matrix-path work and arithmetic-preserving fusion**, not a wholesale scheduler rewrite. Preserve every target loop, context position, cache semantic and API feature. The earlier shorthand “FP64 gates” was incorrect; source inspection at Colibri `6b2aa2fb291ac47f486240e76bf2cf6378d6e8af` establishes the distinction (see `recurrent-cache-candidate-g0.md`).

- Matrix kernels reportedly consume 84% of Colibri's active GPU time (task-provided figure). Eliminating all other active-GPU work would yield at most `1 / 0.84 = 1.19x` active-GPU speedup; this is not a wall-time bound if host gaps also matter. Halving matrix time would imply `1 / (0.42 + 0.16) = 1.72x`, assuming unchanged other work.
- Prioritize packed Q5_K/Q6_K reads/dequantization, projection grouping, input reuse and launch/epilogue fusion **without changing the existing accumulation order, FP32 gate math or stored values**. The references do not supply an already-qualified kernel for this precision contract.
- CUDA Graphs help host-bound execution, but cannot remove the GPU duration of thousands of small kernels or the matrix bandwidth cost.
- Continuous depth batching's gains depend on early exits and multiple available requests. It provides no demonstrated gain for one fixed-full-depth request.
- Full-depth-verified self-speculation/wavefront is a potentially relevant **single-request** weight-amortization technique, unlike inter-request batching. It requires exact cache ownership, rejection rollback, full-functionality handling and local numerical qualification. Do not conflate this with early exit or approximate shared-KV wavefront.

## 1. Verified NVIDIA Dory identities and baseline mechanics

### llama.cpp

- Actual PR: https://github.com/ggml-org/llama.cpp/pull/30306 — **“dory support for llama.cpp”**, author `brianchmielNV`. GitHub API reported **open, unmerged**, head `8481bd0fde646c3f0423cd09320fe9b85b5fb0a5`.
- Identity/status source: https://api.github.com/repos/ggml-org/llama.cpp/pulls/30306
- Inspected implementation: https://github.com/brianchmielNV/llama.cpp/blob/8481bd0fde646c3f0423cd09320fe9b85b5fb0a5/src/models/dory.cpp
- Physical tensors are shared across virtual recurrent layer executions; input/output blocks run once. Each loop injects the retained input state and normalizes. Implements post-RoPE Q/K normalization, attention output gate, scaled SwiGLU, normalized interpolation residuals, and vocabulary logit scales.
- `per_loop` keeps independent histories; `last_loop` aliases recurrent caches so previous tokens retain final-loop KV and the current chunk is overwritten each loop. This **changes predictions and makes chunking semantically important**; it is not a transparent memory optimization.
- PR body reports BF16/Q4_K_M/Q5_K_M checks, 96/96 numerical comparisons separately on CPU/CUDA and 36/36 serving smoke tests. These are correctness counts, not throughput benchmarks. Metal, full CI/long context incomplete; context shifting, runtime re-save and K>4 unsupported in the stated scope.

**Useful measured failure, with Windows relevance:** https://github.com/ggml-org/llama.cpp/pull/30306#issuecomment-6282055339

- RTX 5070 Ti, Q5_K_M, per-loop cache, context 4096, batch/microbatch 512, **F16 KV**, flash attention, 512 input/128 output, greedy, no prefix reuse, one warm-up plus five runs.
- BF16 scale vectors incorrectly fell back to CPU because placement probed a mixed-type multiply rather than the graph's F32-cast multiply. GPU scale placement changed decode **25.67 ± 1.26 → 79.94 ± 0.99 tok/s (3.11x)**, prefill **2232 → 3135 tok/s**. Author reports Windows and WSL validation.
- Fix confirmed by reporter: https://github.com/ggml-org/llama.cpp/pull/30306#issuecomment-6301659602 . Partial-offload/physical-vs-virtual-layer bugs were then reported; subsequent reporter confirmation: https://github.com/ggml-org/llama.cpp/pull/30306#issuecomment-6322171821 .
- Applicability: verify *all* scales/gates/head are resident, with no CPU bounce. Do not budget a 3.11x gain for an already GPU-resident Colibri path; F16 KV violates the present contract.
- Published Q5_K_M has QAD-trained weights; quantizing BF16 anew does not reproduce them: https://github.com/ggml-org/llama.cpp/pull/30306#issuecomment-6274351722 .

### vLLM

- Actual PR: https://github.com/vllm-project/vllm/pull/60149 — **“[Model] Add Dory support”**, author `shan18`, **merged 2026-10-25**, commit `75fc05a53a366068f534a61ab3ee6b50485419f2`.
- Identity/status: https://api.github.com/repos/vllm-project/vllm/pulls/60149
- Inspected source: https://github.com/vllm-project/vllm/blob/75fc05a53a366068f534a61ab3ee6b50485419f2/vllm/model_executor/models/dory.py
- `justnorm` explicitly converts to FP32 and reduces in FP32; outputs return to input dtype. Unlike Colibri's FP64 normalization sums, these sums are FP32; both implementations use FP32 gate arithmetic, not FP64 gates.
- Already groups Q/K/V using `QKVParallelLinear`, gate/up using `MergedColumnParallelLinear`; weight-loader mapping preserves checkpoint projection identities and validates shapes. Recurrent weights are reused while attention modules/cache identities are loop-specific in `per_loop`.
- Explicitly rejects tensor parallel size other than one. Neither the PR identity nor inspected implementation establishes strict packed-Q5_K/Q6_K/FP64 performance.

## 2. InferMatrixLab/vllm-rlt: engine, not a vLLM plugin

Primary sources (subsequently pinned by actual-source G0 inspection to main `4821d47cec92aa1d7d2ec4be5f589d19b2794ae3`, GitHub author/committer timestamp 2026-11-24):

- https://github.com/InferMatrixLab/vllm-rlt
- https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/README.md
- https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/docs/unified_execution.md
- https://github.com/InferMatrixLab/vllm-rlt/blob/4821d47cec92aa1d7d2ec4be5f589d19b2794ae3/docs/dory.md

Standalone vLLM-inspired engine; it does not require vLLM. Stage owns resources/deployment, loop is the local scheduling unit; explicit PRELUDE/RECURRENT/CODA progress, depth-aware paged KV, graphs/static buffers and optional async/speculative paths. Current README advertises Ouro-1.4B/2.6B, fixed-two-loop Nanbeige4.2-3B and fixed-depth synchronous Huginn-0125. **No matched Nanbeige performance evidence was established in these inspected sources.**

Historical October campaign: Ouro-1.4B **BF16, B300, FA4**, four target loops, three 60-second-admission-plus-drain runs per cell. Base optimized vs Vanilla: W1 (128/128, C1) throughput **+149%**; W3 (4096/128, C1) **+99.2%**. These combine scheduling, graphs, buffers, padding, UVA and packed prefill, not one isolated change. Full output equivalence **has not passed**: W2 first-sample equality **49/64**, W5 **30/32**. Frozen base `c3ce15540d57893abb92b01f090c26659ebdf21c` had **local modifications**, so HEAD alone cannot reproduce measurements. Two-GPU PD is not evidence for this single-GPU system; PD alone lost to two replicas in the reported comparisons.

**Important source inconsistency:** README's Dory scope says graphs/async/speculation are rejected or unqualified; `docs/dory.md` describes newer graphs/async and synchronous speculation with measured results. Treat `main` documentation as evolving, not one pinned released capability matrix.

The more detailed Dory page reports:

- Native Dory compacts cache ownership to 36 attention sublayers, not all 72 attention/MLP sublayers. **Correction after code inspection:** boundary KV is only *written* at depth zero, but the pinned `KVCacheManager` still reserves all 36 layer slots in every depth plane. Colibri already allocates only live attention virtual slots; do not import the external dead-boundary packing gain.
- Real A100 BF16 vs FP32 CPU dense oracle on a **five-token prompt**, loops 1/2/4: top-20 overlap 20/20, four greedy tokens identical; max logit differences **0.0422/0.0656/0.0712**. Oracle is **not the executable vLLM runtime**.
- GH200 BF16 two-loop, 1 × 32256 prompt + 64 generation: decode **9.4 sync eager / 41.2 sync graph / 8.5 async eager / 44.8 async graph tok/s**, single shared-host runs after one warm pass. Not Windows, RTX 5080 or strict precision.
- FP32 execution modes agree on tested requests; BF16 async graph changes tokens at ≥32 requests as batches change.
- Synchronous eager full-target speculation: FP32 equality 8/8, 16/16 or 32/32 across reported arms; BF16 only **3–6/8**. Real sampled speculation not tested; graphs/async plus speculation not qualified.
- Single request, 8000 prompt + 96 output, four loops: wall **23.3 s baseline → 14.5 s block 1→4 K3 / 15.9 s pipeline 1→4 K3**, BF16; some cells single runs and baseline repetitions vary greatly. The source explicitly warns **not to carry eager-host-bound ratios over to graph-captured execution**.

## 3. ExactLoop: valuable exactness discipline, not a Dory benchmark

Verified paper identity: **What Sets the Serving Speed of Looped Language Models? Measurements and Optimizations Graded by Exactness**, Lu et al., submitted 2026-11-03, v1:

- https://arxiv.org/abs/2611.05150
- https://arxiv.org/html/2611.05150v1

Studies Ouro fixed four loops and Huginn fixed 32 on GH200 plus initial RTX 5090 measurements, building on vllm-rlt `66920da`. No strict Dory Q5_K/Q6_K benchmark.

| Mechanism | Evidence | Transfer limit |
| --- | --- | --- |
| Fuse whole-loop submissions | Ouro RTX 5090 B1 submissions 6→3, TPOT **16.2→16.3 ms**, **0.99x** throughput | Host submission count is not automatically the bottleneck |
| Exact RMSNorm/RoPE/SiLU fusion | Ouro 5689→2885 kernels/token (three-kernel norm), GPU **13.05→8.91 ms**; later one-kernel set **1.11–1.59x**, **1014/1014** requests identical | Preserve reference summation tree, intermediate rounding and math implementation; exactness limited to tested GPU/software/shapes |
| Rounding fences | Inline PTX conversions/multiply prevent compiler elision of intermediate BF16 rounds and FMA contraction | General principle applies; BF16 fences do not implement Colibri's FP64 sums and FP32 `expf` gate arithmetic |
| Group QKV and gate/up GEMMs | Seven→four per layer; B1 decode GPU time **−12%**, throughput **1.06–1.12x** | Bitwise on tested cuBLAS/GPU, **not L40S**; must qualify local packed-Q kernels |
| Huginn live-plane packing | 256 reserved slots vs 132 live, **1.88x** capacity; **233/233** equal at fixed batches | Colibri already excludes MLP and duplicated boundary slots; this is not a new local saving |
| Full released defaults | GH200 Ouro C1 **55.9→109.2 tok/s (1.95x)**; Huginn C1 **11.3→19.9 (1.77x)** | Combined defaults include changed arithmetic/batches; not strict-equivalence headline |

Failures/caveats worth retaining:

- Approximate fusion was no faster; on initial 87-question GSM8K check it scored 61/62 vs 64 correct. Larger 1319-question comparisons weakened the regression conclusion, but approximations remained unshipped because not bitwise and not faster.
- Packed prefill changed greedy sequences; full GSM8K deltas Ouro **−0.99 points**, Huginn **−0.61**, with intervals allowing losses beyond one point. Not a strict-equivalence optimization.
- Position-keyed Huginn noise removes draw-order dependence but GPU cached/cold equality only **108/128** full hits; it is irrelevant to deterministic Dory unless similar randomness exists.
- Speculation Ouro **1.52x at C1**, **0.75x at C32**: extra draft work hurts saturation. Graph-budget exhaustion silently caused eager fallbacks; larger graph caches helped.
- Two of ten online Ouro runs aborted with illegal GEMM memory access; unresolved suspected cross-stream lifetime issue. Headline repeats often retain only two runs; some component deltas are within 17–33% variation.
- Appendix A says artifact omits raw traces/logs/historical harness and cannot reproduce the full campaign. **A public ExactLoop repository URL was not verified from the inspected paper text; do not invent one.**
- PD's up-to-3.3x requires two GPUs and fastest arm disables peer error handling; not applicable here.

## 4. Continuous Depth Batching: accurate identity, constrained relevance

**Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching**, Schwethelm, Rueckert and Kaissis; v1 2026-08-10, inspected v2 2026-09-25:

- https://arxiv.org/abs/2608.09444
- https://arxiv.org/html/2608.09444v2

Schedules stage queues between loops; removes exited tokens and optionally refills from other requests. Depth-indexed LAST_EXITED copies final KV forward; SHARED overwrites one plane and can change accuracy. Lookahead gate decides exit one iteration ahead to overlap host preparation; minimum exit depth two.

Single H100 80GB, Ouro-1.4B max four loops, Huginn-3.5B max 16; recorded/replayed exit decisions and reference output lengths. Ouro refill **1.32–1.53x** full-depth CB, **96–99% of estimated available early-exit speedup**; Huginn no-refill **1.30–1.37x**, **83–96%**. “99%” is not a 99% throughput increase. At full depth CDB retains **95–99%** of CB throughput: no demonstrated full-depth gain. GPU idle time example **10.27% synchronous → 0.56% async/lookahead**.

Applicability: useful architecture/weight-reload and KV-ownership reasoning; not authorization to reduce Dory depth or change its gates/cache semantics. One request cannot refill with its next autoregressive token before that token is produced unless a separate verified speculative mechanism supplies it. The paper's queueing gains do not establish a strict single-request optimization.

## 5. Additional directly relevant Dory single-user reference

https://github.com/chrisbennight/dory-vllm-experiments/blob/main/README.md

Independent RTX 4090 Linux NVFP4 experiment (not NVIDIA's upstream baseline): custom packed-weight GEMV, fused nGPT sublayers/attention, optional INT8 head, wavefront decode. Files explicitly identified in source: `kernels/w4a16_gemv.py`, `dory_attention.py`, `dory_mlp.py`, `dory_decode_attention.py`, `dory_wavefront_engine.py`, and `docs/BENCHMARKS.md`.

Four loops, 128 prompt/1024 output: shipped vLLM **78.0**, Triton attention **99.8**, fused **125.7**, INT8 head **131.1**, per-loop wavefront **194.2**, shared-KV wavefront **243.4 tok/s**. Corrected suite disables prefix caching; earlier long-prompt measurements were inflated by unintended reuse. Extra fused weight copies cost KV capacity and 2–3% throughput in one high-concurrency case.

For strict Colibri: **NVFP4 kernels and INT8 head are not admissible replacements for packed Q5_K/Q6_K**, and shared-KV wavefront is explicitly approximate relative to serial shared-KV execution. The admissible research idea is amortizing the original packed weights across verified in-flight tokens, with per-loop histories preserved and full target verification; no source establishes speed or FP64 exactness for this configuration.

## Acceptance boundary for any later proposal

Hold checkpoint bytes, packed representation, loop count, context/sliding/full attention, cache mode/chunk semantics, FP32 activations/KV, FP64 normalization/softmax sums, FP32 `expf` gates and all supported sampling/stopping/API behavior fixed (do not assume unsupported logprobs are implemented). Separate decode GPU time, host gaps, prefill and end-to-end latency. Require intermediate numerical checks, long-context/window-boundary checks, rollback/state tests and all-feature serving checks; a task score or short greedy agreement is not proof of this contract. None of these sources establishes an RTX 5080 Windows strict-precision speedup in advance.

## G0 actual-source follow-up

See [recurrent-cache-candidate-g0.md](recurrent-cache-candidate-g0.md) for pinned Dory/Ouro/Nanbeige/Huginn functions, concrete depth addressing, verification/rollback guards, the local live-slot allocation proof and candidate ranking. In particular, pinned RLT rejects boundary-model prefix caching, whereas Colibri already has a single-owner prefix checkpoint with sliding-ring restoration. RLT's online split-KV softmax uses FP32 partial sums and changes the value/reduction tree; it is not a drop-in exact kernel for Colibri.
