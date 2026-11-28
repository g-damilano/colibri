# Packed-word integer decoder: G0

## Identity and scope

- Candidate worktree: `dory-matrix-reference`.
- Verified clean baseline HEAD: `6b2aa2fb291ac47f486240e76bf2cf6378d6e8af`.
- Independent of the rejected half-shared-memory trial. No activation storage,
  matrix tiling, row grouping, or floating-point expression changes.
- No GPU execution/build, commit, push, or agent delegation by this worker.
- This report and the CPU result are documentation copies; candidate source
  and the CPU helper remain in the candidate worktree pending parent review.

## Source findings

`c/cuda_bd.cuh`'s `bd_gemv_f_body` assigns one 32-weight unit per lane,
with lane units visited in increasing steps of 32. Eight adjacent lanes cover
one 256-weight K block. The retained `FMT=113/114` specializations still call
`bdf_decode`, which reads block length/bytes through `__ldg(tab + ...)` and
computes division/remainder from those device-loaded values. Knowing the
format at compile time does not by itself make those loaded values constants.

Q5_K reads the same 32 high-bit bytes in all eight lanes; low-bit bytes are
shared by each pair of lanes. Q6_K low bytes are reused by pairs and high
bytes by groups of four. Warp shuffles could share these, but need many
shuffles, special handling of partial warps, and new live registers. These
are cached duplicate accesses, not necessarily duplicate DRAM transactions.
Given only 9-14% reported DRAM utilization, do not pursue a shuffle rewrite.

Each byte read uses `bd_u8at`, which reads a 32-bit word. Explicit groups of
four decoded bytes can reuse one packed low word and one high word. The
compiler may already combine some byte accesses, so no instruction/load
reduction is claimed until generated code is inspected. Q6_K's 210-byte
blocks alternate word alignment; use existing `bd_ldu`, not aligned `uint4`
loads. Last high/low word reads remain inside their arrays.

Actual local Inkling source: `c/inkling2_cuchain.h` calls `cc_matmul` and
documents its common GGUF path through `cuda_bd.cuh`; `c/backend_cuda.cu`
contains both that exact-float path and alternative quantized/tensor paths.
The historical `c/backend_cuda_ink.cu` explicitly rounds both operands to
BF16 and is inadmissible. Common integer/Q8 and half tensor paths are also
inadmissible, not proposed as substitutes.

External llama source in the local `dory-reference` checkout:
`ggml/src/ggml-cuda/dequantize.cuh`, `dequantize_q5_K` and
`dequantize_q6_K`, confirms fixed 256-weight geometry and the same
nibble/high-bit/scales mapping. Its 64-thread element mapping and
dequantize-then-dot arithmetic cannot replace the existing dot grouping.
No external code copied.

## Decision: narrowly justified G1

Implement an opt-in decoder for the already specialized multi-row Q5_K/Q6_K
path only. Use `u >> 3`, `u & 7`, fixed 176/210-byte blocks, explicit packed
word reuse, and unchanged scalar scale/min multiplication expressions.
The entire FP32 dot/reduction body remains shared and unchanged.

Expected benefit: fewer runtime integer geometry operations, with possible
additional byte-load/extract simplification. No numerical speedup prediction.
The existing 80-register/thread and shared-memory occupancy limits remain;
this does not solve occupancy, and compiler CSE may erase most load benefit.
Risk: extra unrolling/register pressure or Q6_K alignment merge overhead may
outweigh integer savings. Keep default off; reject if paired GPU measurements
or resource inspection show regression. No bounded K-stage tiling: it would
need barriers/extra shared staging and is materially more complex.

## Planned validation

1. CPU compile a harness containing the actual new helper and original
   decoder's Q5_K/Q6_K branches. Compare integer arrays and scale/min float
   bits for all eight units, many packed blocks, and both Q6_K alignments.
2. `git diff --check`; inspect that FP32 accumulation/reduction is unchanged.
3. Parent alone builds CUDA and checks baseline/default/opt-in primitive
   outputs, resource costs, and paired matrix/prefill timings. Default/unset
   must remain the old kernel route. Expand model acceptance only if admitted.

## G1 outcome (CPU-only, not qualified for retention)

Candidate-worktree changes:

- `c/cuda_bd.cuh`: `bdf_decode_packed<13/14>`, a separate
  `bd_gemv_f_packed_k<4,113/114>` wrapper, compile-time decoder dispatch in the
  existing float body, and startup selector `COLI_CUDA_BD_FLOAT_PACKED=1`.
  Unset, `0`, or any value other than exactly `1` leaves the original routes.
  Existing `COLI_CUDA_BD_FLOAT_STATIC=0` also bypasses the candidate. Serial
  (`nr == 1`) and other formats remain unchanged even with the selector on.
- `c/tools/test_dory_packed_decode.py`: CPU-only MSVC harness generator,
  extracting the actual helper and original Q5_K/Q6_K branches from source.
- `docs/experiments/dory-native/matrix-packed-cpu-check.json`: passing result
  and SHA-256 identities for the checked CUDA source, generated harness, and
  ephemeral CPU executable. No CUDA DLL/build artifact was produced here.

CPU result: **131072 units / 4194304 integer codes / 524288 scale/min float
bit comparisons passed**, across 8192 packed blocks per format. Includes
all eight unit positions, alternating Q6_K block alignment, zero/ones code
blocks and deterministic random metadata/codes with finite half scales.
Half conversion is emulated on CPU; GPU intrinsic/codegen is not validated.
The original decoder's `f16(ld32(...))` reads a guard word after the final
Q6_K half in a fully packed row; the harness supplies it only for the
reference and tightens the bounds before calling the candidate, which passes
without that guard. This is a source observation, not a production bug fix.

Exact successful command (PowerShell, in the candidate worktree):

```powershell
& 'C:\Users\giaco\AppData\Local\Temp\opencode\dory-venv\Scripts\python.exe' c/tools/test_dory_packed_decode.py --msvc-setup C:\Users\giaco\AppData\Local\Temp\opencode\dory-msvc\setup_x64.cmd --output docs/experiments/dory-native/matrix-packed-cpu-check.json
git diff --check
```

The plain `python` alias was unavailable; the installed venv worked. The
harness was corrected for Windows CMD quoting, MSVC's restrict spelling,
and the reference-only guard word before the passing check. Generated
sources/objects/executables were scoped to a temporary directory inside the
candidate worktree and removed after each check.

Diff inspection: original lane/unit loops, shared float4 loads, `a/b/xa/xb`
updates, per-unit scale/min combination, accumulator updates, warp XOR
reduction, and stores are unchanged. Packed file bytes are not transformed.
No FP16 activation/product, quantized activation, TF32, normalization, gate,
pointwise, or model-state code is changed. Compile-time false dispatch retains
the original fixed kernel names.

Precision distinction: normalization sums remain **FP64**; the existing
pointwise gates remain **FP32**, not FP64. In
`c/dory_cuda_attention.cuh::dory_point_kernel`, mode 0 computes `value * scale`;
mode 1 computes `g = value * scale`, `u = b * up_scale`, then
`(g / (1 + expf(-g))) * u`; the remaining mode computes
`gate = b * scale`, then `value / (1 + expf(-gate))`. These retain the existing
`__fmul_rn`, `__fadd_rn`, `__fdiv_rn` operations and FP32 `expf`.

Suggested parent admission: one CUDA compile/resource check and paired
primitive/prefill screening before considering more qualification. Use fresh
processes with `COLI_CUDA_BD_FLOAT_PACKED=0` versus `=1`; compare
`bd_gemv_f_fixed_k<4,113/114>` versus `bd_gemv_f_packed_k<4,113/114>`. Reject
without API/long-context expansion if register/spill costs or timings regress.
Build command, **not run by this worker**:

```powershell
$env:DORY_MSVC_SETUP = 'C:\Users\giaco\AppData\Local\Temp\opencode\dory-msvc\setup_x64.cmd'
cmd /c c\tools\build_dory_cuda.cmd CUDA_TOOLKIT_DIR OUTPUT_DIR sm_120
```

Parent subsequently admitted one serial strict CUDA build, minimal G1
three-backend vector equality, and G2 two paired 64/1025-prefill screens.
Those runs belong exclusively to the parent queue; their outcomes are not
asserted in this CPU-only report.

The half-shared trial's supplied result (prefill -9.05%, rejected) does not
motivate any row-count or shared-budget sweep here. Grouped-projection work
is separate; this candidate touches the float body's decoder dispatch and
therefore requires manual conflict review, not presumed additive integration.

External-source identity (read-only): llama checkout HEAD
`8481bd0fde646c3f0423cd09320fe9b85b5fb0a5`; `dequantize.cuh` Git blob
`651524be7b3e51c8689e731d1207d21167e9d3f0`.
No GPU compile/run, numerical model acceptance, resource measurement, or
speedup claim has been made by this worker.
