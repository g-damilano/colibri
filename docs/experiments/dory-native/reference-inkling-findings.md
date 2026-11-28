# Local Inkling resident CUDA source review

Inspected at common baseline `6b2aa2fb291ac47f486240e76bf2cf6378d6e8af`.
No GPU runs were repeated for this review. Source-reported measurements below
are not precision-matched Dory performance claims.

## Actual execution and memory

- `c/backend_cuda_ink.cu:51–94`: old synchronous BF16 matrix backend rounds
  activations to BF16 and synchronizes after every matrix. Not strict Dory.
- `c/inkling2_cuchain.h:25–32,198–229`: resident chain instead resolves packed
  GGUF tensors through the common backend, migrating BF16 weights once rather
  than retaining duplicate GPU weight copies.
- `c/inkling2_cuchain.h:700–810`: actual recurrent loop passes, resident
  attention/router/experts; host path resumes when experts are not resident.
- `c/cuda_chain.cu:2132–2161`: frame bookkeeping/event submission, **not**
  CUDA Graph capture or executable replay.

`docs/cuda.md:318–341` records RTX PRO 4000 Blackwell Mini UD-Q4_K_XL,
all experts resident, ~570 prompt/100 decode tokens:

| Path | Prompt tok/s | Decode tok/s |
|---|---:|---:|
| Per matrix | 106–107 | 17.8–18.1 |
| Chain, host experts | 283–286 | 20.0–20.6 |
| Chain, resident experts | 283–286 | 25.8–26.6 |
| Plus split attention | 285–289 | 40.9–41.1 |

Important failures/limits: GGUF expert comparisons use `GQ_EXACT=0`;
split-attention reduction ordering changes near-tie output after ~45 tokens
in a 300-token answer; chain/per-matrix also eventually diverge. Small-model
runs did not improve (1.24–1.27 versus 1.26–1.29 tok/s); expert/read contention
erased dense-path gains. Initial matrix migration cost ~4.5 s.

## Already transferred to Dory

`c/dory_cuda_resident.h:35–38,89–108,164–235` already has original packed
uploads, persistent FP32 activation/KV, physical/virtual-depth separation,
one forward frame, logits-only readback, batched per-loop prefill and
final-row-only prefill output projection. Last-loop remains serial.
`c/dory_cuda_weights.h` adds qualified opt-in borrowed packed arena ownership.
`c/dory_cuda_kernels.cuh` already fuses normalized residual interpolation with
FP32 products and FP64 sums. `c/dory_cuda_attention.cuh` already has retained
bounded short-context fusion. These are not new candidate mechanisms.

## Distinct opportunities and failed neighbors

`c/backend_cuda.cu:1919–1938` routes exact mode to float packed execution,
bypassing integer MMQ and nonexact large-row GEMM.
`c/cuda_bd.cuh:1585–1664` stages whole FP32 input rows in padded shared
`float4` layout, decodes each 32-weight unit per lane and reuses it across
up to four activation rows. Q5_K/Q6_K field extraction is at `:595–618`.
Dot grouping, scale/min expression and warp-XOR reduction must be preserved.

Distinct candidates:

1. Packed word/vector-load and common integer-field extraction reuse.
2. Bounded K-stage activation tiles instead of whole-row shared allocation,
   preserving each lane's unit/accumulator order; barrier/reload cost is a risk.
3. Group independent Q/K/V/gate and FFN gate/up projections over common input.
4. Real graph replay with correct dynamic parameters, separately budgeted
   against host gaps rather than matrix duration.

Do not repeat `PERFORMANCE.md` failures: global row2/row8 ~73.40/74.45 vs
row4 ~85.54 prompt tok/s; global cached input ~62.5 vs shared ~84.47; shared
input-sum cache reduced instruction count but lost 15.0% decode/5.9% prefill,
with selected L2 sectors 475,136→3,637,678.

## Precision audit

The validated pointwise gate kernel uses FP32 `expf` and explicit FP32
operations (`c/dory_cuda_attention.cuh:9–24`), whereas normalization and softmax
sums use FP64. Preserve those actual formulas. Do not describe all gates as
FP64 or silently change them to satisfy an inaccurate shorthand.
Old Inkling BF16 activation rounding, integer MMQ, existing nonexact SwiGLU,
FP16/BF16/TF32 tensor-core paths and unqualified split reductions are not
strict replacements.
