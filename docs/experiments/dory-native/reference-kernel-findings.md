# Source-led kernel findings

Inspection date: 2026-11-28. External results are not local performance claims.
Sources below were read as code, including dispatch and failure comments.
Mutable branch links were resolved to these revisions during inspection:

| Repository | Revision |
|---|---|
| ggml-org/llama.cpp | `2881150433e320c3167fd54745d37b993863da2c` |
| Dao-AILab/flash-attention | `4b6dee0c070a169a770f2ee3ebc18f2f2a9ed558` |
| NVIDIA/cutlass | `5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee` |

## Packed GEMV/GEMM: mechanisms, not interchangeable arithmetic

[llama.cpp mmvq.cu](https://github.com/ggml-org/llama.cpp/blob/2881150433e320c3167fd54745d37b993863da2c/ggml/src/ggml-cuda/mmvq.cu)
uses format-specific dot functions, architecture/shape dispatch, multiple
rows per block and fused gate/bias/GLU epilogues. `mul_mat_vec_q` explicitly
consumes `block_q8_1` activation blocks; its Q5_K/Q6_K paths therefore cannot
replace Dory's FP32-activation path without changing its arithmetic regime.
[mmq.cuh](https://github.com/ggml-org/llama.cpp/blob/2881150433e320c3167fd54745d37b993863da2c/ggml/src/ggml-cuda/mmq.cuh)
likewise dispatches quantized-activation MMA dot functions.

Transferable: specialize decode once, reuse decoded weights across activation
rows, vectorize/coalesce packed loads, fuse independent projection epilogues,
choose GEMV versus tiled GEMM based on actual shape and device. Not transferable
as strict arithmetic: activation quantization or the reference's GLU formula
where Dory requires FP64 gates and its own scale/normalization ordering.

The Blackwell dispatch in `ggml_cuda_should_use_mmvq` records RTX 5090 tuning:
Q5_K switches above six activation columns, Q6_K above seven. This is useful
evidence that repeated GEMV is not a universal prefill architecture, **not**
an RTX 5080 threshold or a precision-matched speed measurement.
Prefetch is explicitly restricted to GB10, with a comment that it regresses
higher-bandwidth parts. RDNA tuning comments also record regressions from
register pressure. Do not import those optimizations globally.

## CUTLASS: distinguish FP32 storage from FP32 arithmetic

[Example 27](https://github.com/NVIDIA/cutlass/blob/5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee/examples/27_ampere_3xtf32_fast_accurate_tensorop_gemm/27_ampere_3xtf32_fast_accurate_tensorop_gemm.cu)
lines 33–60 decomposes FP32 operands into two TF32 parts, performs three
products, and explicitly discards `a_small*b_small`. `OpMultiplyAddFastF32`
is therefore **not** strict FP32 multiplication simply because input/output
storage is float. It belongs to an explicitly different numerical regime;
do not admit under the current no-reduced-precision contract.

[Example 78](https://github.com/NVIDIA/cutlass/blob/5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee/examples/78_blackwell_emulated_bf16x9_gemm/78_blackwell_emulated_bf16x9_gemm.cu)
uses all nine products of three BF16 components per operand, but targets
SM100a, `Sm100`, two-SM TMA schedules and a 256×128×16 tile. It is not a
drop-in kernel for RTX 5080/SM120. Even emulated SGEMM must establish rounding,
subnormal behavior and accumulation error independently; no bitwise claim.

[Example 79a](https://github.com/NVIDIA/cutlass/blob/5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee/examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu)
targets SM120 but uses NVFP4 inputs and BF16 output. Its comments explicitly
exclude TMA multicast and dynamic datatypes on GeForce. Persistent scheduling,
overlapped load/compute and epilogue fusion are useful designs; NVFP4
requantization is not admissible for original Q5_K/Q6_K weights.

No CUTLASS example timings have been reproduced locally. Do not compare
large square GEMM or vendor low-precision peak rates to small-batch strict
Dory inference.

## FlashAttention: dispatch and IO locality transfer before precision

[flash_fwd_launch_template.h](https://github.com/Dao-AILab/flash-attention/blob/4b6dee0c070a169a770f2ee3ebc18f2f2a9ed558/csrc/flash_attn/src/flash_fwd_launch_template.h)
implements tiled normal and split-KV paths plus an explicit combine kernel.
It selects tile shapes using head dimension, causal/local attention and
hardware shared-memory properties. The aligned `num_splits=1` path is kept
separate to preserve standard-kernel numerical behavior and avoid pathological
compile times. Comments record 18–85% slower alternatives from warp-count,
tile-shape and spilling changes for particular shapes; these are source
authors' case-specific observations, not local results.

Transferable: bounded fusion, avoid score materialization, resource-aware
tiles and explicit split/combine tradeoffs. Already partly retained by Dory's
short-context fusion. Online/split softmax changes reduction order; FP16/BF16
attention or replacing FP64 sums is not admitted. Historical Dory long-context
fusion regressions remain decisive until a materially different design has
new G0 evidence. Attention's small short-decode share bounds its priority.

## CUDA Graphs: inspect graph update cost, not just replay

[ggml-cuda.cu](https://github.com/ggml-org/llama.cpp/blob/2881150433e320c3167fd54745d37b993863da2c/ggml/src/ggml-cuda/ggml-cuda.cu)
lines 3200–3267 implement executable update, destroy/reinstantiate fallback,
end-capture, instantiate and launch. Later dispatch captures only when needed
and reuses graph instances; graph execution is architecture-gated.
This is a concrete design reference for cached execution topology, not proof
that per-token recapture/update is cheap.

For Dory, embedding token ID, RoPE position, KV append/read extents, sliding
wrap and recurrence/cache mode must remain correct. Device parameter blocks
or bounded graph variants are preferable to updating thousands of kernel
nodes each token. Preserve error propagation, cancellation, replay and
selectable strict execution. Graphs remove host launch/scheduling costs, not
the dominant matrix arithmetic. Current non-kernel traced ROI is not purely
launch overhead and must not be treated as fully recoverable.

## Admission implications

- Prioritize exact packed compute/layout or tiled SIMT alternatives against
  the measured matrix fraction; retain the current packed path as reference.
- Consider graphs as a distinct, medium-cost orchestration strategy, with a
  prototype that measures parameter-update/capture amortization.
- Reject low-precision tensor-core substitutions at G0 under current policy.
  Multi-component exact-representation algorithms require a separate proof
  and hardware/cost assessment before implementation.
- Existing per-device thresholds are starting hypotheses only. Screen short
  and long contexts and full-logit checks before large regression campaigns.
