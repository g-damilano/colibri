# Q norm -> scale: isolated test-only G1 prototype

**Implemented in the assigned isolated worktree; not compiled or GPU-tested.**
No production code/header, ABI, resident routing, model/cache/depth/default,
main source, grouped code, or gate/`expf` fusion was changed. No commit/push.
Parent exclusively owns compilation and the GPU queue. This report is the
only main-workspace file added for this implementation.

## Location and contract

Worktree:
`C:\Users\giaco\.local\share\opencode\worktree\572e73\dory-point-norm-reference`

Verified worktree HEAD:
`1af3c5d520790325569f32a3d5819bd95fb7194b`.
Tracked diff against that base is empty; only these three new files exist:

- `c/tests/dory_q_norm_scale_candidate.cuh`: explicitly named test derivative
  of the retained norm kernel, plus a private contiguous-layout test launcher.
- `c/tests/test_dory_q_norm_scale.cu`: standalone synthetic CUDA harness;
  no backend DLL/model required.
- `c/tests/test_dory_q_norm_scale_source.py`: five cheap CPU source/index checks.

The candidate body is identical to `dory_cuda_norm_kernel` except an added
head-scale pointer and one final `__fmul_rn` in each store path:

```
head_scale = qs + (blockIdx.x % heads)*hd
y[col] = fmul_rn(fmul_rn(fmul_rn(value,inverse),scale),head_scale[col])
```

It calls the actual retained `dory_cuda_sum` and
`dory_cuda_inverse_norm`, preserving the 256-thread mapping, FP32 squares,
FP64 lane/shuffle tree, epsilon and two separately rounded normalization
multiplications. The added multiplication is **after** normalization.
Scale lookup repeats across token rows, not heads. No scale enters the sum.
Dispatch remains NV=1/4/16/32 at width 256/1024/4096/8192 boundaries.
The copied NV=0 body is source-checked but not dispatched: hd>8192 is rejected,
matching the supported attention head-width bound. No broad-width new algorithm.

Scope is the resident contiguous `[token][head][col]` layout, with independent
input/output/scale base offsets, not an arbitrary-stride public API. Launcher
preflight validates dimensions, product overflow, finite positive epsilon
including underflow, span counts, offset/address overflow, alignment, exact
in-place or nonoverlap, and output/scale nonoverlap. Span allocation metadata
is supplied by the harness; this is not a production buffer/device validator.
Rejected calls return before CUDA access. No fallback after launch failure.

## Device oracle and coverage (provided, unexecuted)

The oracle invokes **actual** `dory_cuda_norm_launch` from the retained
`c/dory_cuda_kernels.cuh`, followed by **actual** `dory_point_kernel`, mode 0,
from retained `c/dory_cuda_attention.cuh`, using `CcDoryPoint` from the retained
chain header. Point width is `heads*hd`, norm width is `hd`, and norm rows
are `token_rows*heads`. No rewritten oracle or host numerical tolerance.
Both arms share an explicitly created nonblocking stream and synchronize
before comparison; neither arm depends on default-stream ordering.

Expected **280 device cases**:

- Actual geometry `(tokens,heads,hd)=(1,16,256),(2,16,256)`.
- Tokens 1/2, heads 3, hd
  `1,7,31,32,33,255,256,257,1024,1025,4096,4097,8192`.
- Each of these 28 shapes crossed with exact in-place/nonalias and five input
  patterns: ordinary finite, all signed zero, signed subnormal/min-normal,
  tiny finite values with underflowing squares, and mixed finite magnitudes.
- Positive head-distinct/column-varying scales and zero scales; same scales
  repeat across both tokens. Inputs remain finite with finite FP32 squares.
- Nonzero input/output/scale offsets and 19-float trailing guards.
- Full allocations compared **bitwise**, including signs of zero and guards,
  not top-1 or partial vectors. Independent checks require finite active
  outputs, unchanged sources for nonalias, unchanged scales, and intact output
  guards. Unused separate output is checked for in-place cases.

Expected **24 invalid cases** run before device initialization, including zero
dimensions, excessive head width, count-product overflow, null spans, SIZE_MAX
offsets, short allocations, shifted aliases through both offsets and distinct
pointer views, scale/output overlap, misalignment and five bad epsilons.
Each checks validator rejection and launcher `cudaErrorInvalidValue`.
Missing GPU or a CUDA error fails, never silently skips.

Harness execution requires `--run-q-norm-scale-g1`; without it exits 2 before
CUDA calls. There is no timing or performance measurement in the harness.
Successful primitive G1 does not establish full-model/logit/cache correctness
or useful throughput, and authorizes no automatic production routing.

## Checks actually run

From isolated worktree root:

```powershell
& 'C:\ProgramData\anaconda3\python.exe' -B -m unittest discover -s c/tests -p test_dory_q_norm_scale_source.py -v
```

**5/5 passed in 0.015 seconds.** Checks cover derivative-body equality after
undoing only the epilogue change, dispatch/block contract, token/head/column
mapping, retained oracle/full-buffer/opt-in source invariants, and test-only
preflight placement. These are source/index checks, not CUDA compilation.
No GPU, build, benchmark, heavy CPU task or download was executed.

## Parent-only build/run after explicit queue admission

Use the parent's already-initialized private MSVC x64 environment (19.44,
shared `/MD`, Windows SDK), existing CUDA 13.2.86 toolchain, and exact strict
sm_120 flags below. Run from the isolated worktree's `c` directory.
No production DLL or installed artifact is rebuilt/replaced.

```powershell
$nvcc = 'C:\Users\giaco\AppData\Local\Temp\opencode\dory-cuda\cuda\bin\nvcc.exe'
$build = 'C:\Users\giaco\AppData\Local\Temp\opencode\dory-q-norm-scale-g1'
New-Item -ItemType Directory -Force -Path $build | Out-Null
$flags = @('-O3','-std=c++17','-ftz=false','-arch=sm_120',
           '-Werror','all-warnings','-Xcompiler=/W3,/WX,/MD,/fp:strict',
           '--cudart','shared')
& $nvcc @flags tests/test_dory_q_norm_scale.cu -o "$build\test_dory_q_norm_scale.exe"
if ($LASTEXITCODE -ne 0) { throw 'G1 compilation failed; stop' }
& "$build\test_dory_q_norm_scale.exe" --run-q-norm-scale-g1
if ($LASTEXITCODE -ne 0) { throw 'G1 correctness failed; stop' }
```

Keep the existing toolkit `bin` on PATH for `cudart64_13.dll`.
Expected final success marker:
`DORY_Q_NORM_SCALE_G1 cases=280 invalid_cases=24 checks=... failures=0`.
Record compiler warnings/errors and complete output. Stop on any mismatch.
No performance or next integration gate is authorized by this report.

## SHA-256: on-disk isolated source

| File | SHA-256 |
|---|---|
| `c/tests/dory_q_norm_scale_candidate.cuh` | `7ed4a2275c11277cdca90b5c8116017accbed753af5ed5d2553ada344ef9b1b8` |
| `c/tests/test_dory_q_norm_scale.cu` | `a5df2866c1ad1513308e36b0f463a135359c4ff67aa0e3d3b18288b910a54625` |
| `c/tests/test_dory_q_norm_scale_source.py` | `f4cc1019bc91f1f29366264dac4557ff0b599a5a01338ff3c97693cbc46200dc` |
