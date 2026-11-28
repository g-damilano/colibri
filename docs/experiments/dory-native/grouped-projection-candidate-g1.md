# Grouped packed decode projections: isolated G1 prototype

**Implemented, default off, not compiled or GPU-qualified. No gains claimed.**
Parent alone owns the build/GPU queue and short/long screen. This is not G3,
and is not combined with the separate packed decoder-field candidate.
Baseline: `6b2aa2fb291ac47f486240e76bf2cf6378d6e8af`.

## Interface and scope

- `DORY_CUDA_GROUP_PROJECTIONS=1` is parsed once at resident-state startup.
  Unset/`0` retains the independent schedule; other values fail startup.
  Enabled execution groups FFN gate/up (2) and attention Q/K/V/gate (4)
  **only for rows=1**. The API also accepts a QKV-only group (3).
- Exact float packed Q5_K/Q6_K formats **113/114**, including mixed groups,
  require the same startup exact predicate as independent packed matmul:
  `GQ_EXACT=1` or `COLI_CUDA_BD_FLOAT=1`. Other formats, nonexact dispatch,
  HIP, rows>1 and insufficient grouped shared-memory capacity are NOT_TAKEN.
  They do not silently change the independent dispatcher.
- `ColiCudaChainOps.matmul_group` is an optional table-tail extension. Old
  tables or null entry return NOT_TAKEN before calling a backend function.
  The engine needs recompilation against the new resident header to opt in;
  a baseline host profiler cannot activate this path merely by loading the
  candidate DLL. No `DoryModel` field or profiler-source change was made.
  Parent may reuse its refreshed `--prime-tokens` profiler source, rebuilt
  against the candidate headers, preserving its relative include resolution.
- Statuses: DONE=1, ERROR=0, NOT_TAKEN=-1, INVALID=-2. Resident fallback
  occurs **only** on NOT_TAKEN. ERROR loses the chain; INVALID fails the
  resident forward without pretending it is missing support. All eligibility
  checks precede CUDA calls; no status after a failed launch permits retry.

## Arithmetic and lifetime

`bd_gemv_f_body` gained explicit logical x/y/grid-x parameters. The generic
and fixed original wrappers pass their original CUDA coordinates. The grouped
kernel maps a CTA union to member-local x and that member's original capped
grid size. It invokes the shared **NR=1** body through per-CTA uniform
113/114 template dispatch. The dot expressions, lane unit assignment,
accumulators and XOR tree are unchanged. Compiler specialization still
requires actual GPU bitwise qualification; source equality alone is not that.

`BdFloatGroup` contains at most four original weight pointers, separate output
pointers, format/shape/row-stride/logical-grid metadata and common input/table
pointers. It is passed **by value** in the kernel launch (size asserted <=512
bytes), never a pointer to a temporary host array. No metadata upload,
per-group allocation, weight repacking or permanent weight duplication.
Original weights, input and output buffers retain their existing stream
lifetime. Group dispatch invalidates backend cached quantized input.

Input shared-memory staging is still **per original CTA**, not shared between
projections. Grouping reduces launches; it does not reduce logical weight
bytes or prove reduced input/DRAM traffic. Native-F32 and multirow kernels
are not grouped. Gate formulas, FP64 sums, norms, RoPE, attention and KV
state are unchanged. Logical matrix counters increment by the group size;
the chain records one op for a successful grouped launch.

The chain deliberately rejects input/output or output/output buffer aliases,
even disjoint offsets in the same `CcBuf`. It checks device, dimensions and
bounds using subtraction/division before pointer formation. Backend raw
pointer preflight additionally checks alignment, range overflow and overlap.

## Files

Production changes, isolated worktree only:

- `c/backend_cuda.h`: status/host descriptor contract and internal async entry.
- `c/backend_cuda.cu`: shared exact predicate, preflight and one grouped launch.
- `c/cuda_bd.cuh`: shared-body coordinate refactor and by-value union kernel.
- `c/cuda_chain.h`, `c/cuda_chain.cu`: optional ABI tail/wrapper and validation.
- `c/dory_cuda_resident.h`: startup selector, decode routing and strict fallback.

Tests:

- `c/tests/test_dory_projection_group.py`: six CPU source/CTA-map invariants.
  Includes byte-for-byte dot-body comparison against the baseline after only
  the three logical-coordinate substitutions, cap/tail ownership enumeration,
  by-value/uniform-dispatch checks and fallback/ABI source checks.
- `c/tests/test_cuda_projection_group_abi.c`: CPU-only mock of old/truncated,
  null and complete ops tables, verifying exact status propagation.
- `c/tests/test_cuda_projection_group.cu`: focused parent-run GPU gate,
  synthetic original packed weights; formats 113/114/mixed, n=2/3/4,
  widths 7/9/65/129 and capped 8201, input widths 256/2048/8192, changing
  input, nonzero offsets and full-buffer bitwise comparison/guard checks.
  It checks S2/native-F32 NOT_TAKEN, invalid count/null/width/alignment/bounds/
  aliases, unchanged launch counters on preflight, and a final injected
  ERROR/lost-context gate. No model or profiler required.

The completed G0 report was copied via patch to the explicitly authorized
main-workspace report path only, with 113=Q5_K correction and G1 authorization
status. That report remains the historical G0 assessment. All implementation
and new tests stay isolated.

## Checks executed

From the isolated worktree root:

```powershell
& C:\ProgramData\anaconda3\python.exe -B -m unittest discover -s c/tests -p test_dory_projection_group.py -v
& C:\ProgramData\anaconda3\python.exe -B -m unittest discover -s c/tools -p test_dory_activity_analyze.py -v
git diff --check
```

Six source/map checks and three existing synthetic activity-analyzer checks
passed. G0 report copies are byte-identical. No C/CUDA compilation, GPU
initialization, model run or timing run was performed. The ABI mock and GPU
harness are **provided but unexecuted**.

## Expected strict commands (parent only, not executed here)

Run from isolated `c`, with the parent's existing private MSVC/CUDA x64
environment, `$nvcc` pointing at the qualified CUDA compiler, and `$build`
an isolated candidate artifact directory. Use the same target and flags as
the retained reference; `sm_120` below is the established local target, not
a cross-GPU exactness claim.

```powershell
$flags = @('-O3','-std=c++17','-ftz=false','-arch=sm_120',
           '-Werror','all-warnings','-Xcompiler=/W3,/WX,/MD,/fp:strict')
& $nvcc @flags -shared -DCOLI_CUDA_BUILDING_DLL backend_cuda.cu cuda_chain.cu cu_xb.cu backend_cuda_ink.cu -o "$build\coli_cuda.dll"
& $nvcc @flags tests/test_cuda_projection_group.cu "$build\coli_cuda.lib" -o "$build\test_cuda_projection_group.exe"
& 'C:\Users\giaco\AppData\Local\Temp\opencode\dory-tools\winlibs\mingw64\bin\gcc.exe' -std=c11 -O2 -Wall -Wextra -Werror -pedantic tests/test_cuda_projection_group_abi.c -o "$build\test_cuda_projection_group_abi.exe"
```

First run the CPU mock, then the synthetic GPU harness on the parent's queue.
Stop on any build warning/error or bitwise mismatch. Do not skip a missing
group ABI or GPU: the CUDA harness fails closed.

Then rebuild the common refreshed host profiler against these candidate
headers and screen **startup selector 0 versus 1 in separate processes**,
with `GQ_EXACT=1`, `COLI_CUDA_F32T=0`, timing/tracing off, unchanged packed
weights, token stream, context, depth and cache mode. Use `rows=1` for a
screen that actually exercises grouping; batch-8 prefill interiors intentionally
do not. Prime to >64 and a ring-wrap position using the parent's
`--prime-tokens`, retaining identical absolute RoPE/KV histories in each arm.
Compare complete final vectors before any throughput interpretation. At least
short-context and long/wrapped cases plus both cache modes precede G3.
Explicitly set all other candidate selectors in both arms; do not inherit a
matrix-agent decoder selector and accidentally test an unqualified combination.

Expected schedule-only reduction for the archived 96-attention/96-FFN
single-row case: 769 -> 385 matrix launches (384 fewer); unchanged other
stages. Verify actual launch counts later if trace-free timing merits it.
Existing analyzer recognizes `bd_gemv_f_group_k` through its `bd_gemv` matrix
name rule. No expected speedup is asserted.

## Source identities

SHA-256 of on-disk bytes in the isolated worktree (before any parent newline
normalization/integration). No commit was created.

| Path | SHA-256 |
|---|---|
| `c/backend_cuda.h` | `3896023428a6d0bf36e9e5529fff02bc34d8dd2bf5af9f73723d1a1d63056921` |
| `c/backend_cuda.cu` | `753a113217ec15e8699813e4de12f12324ff00eb9d238294b2e1914e985b4f06` |
| `c/cuda_chain.h` | `6e599d26f0b0b5d869b39cc69955919bee53111bf064f34a2f36054f4cefac2f` |
| `c/cuda_chain.cu` | `d6cecf1454cff36db9f62fd7b7cb3b47da942519e7e0df7f195909d98bcf81f1` |
| `c/cuda_bd.cuh` | `c42266581bdf7d502eb60b0777976156c9cc746a25a1be77e1e8600341af4180` |
| `c/dory_cuda_resident.h` | `86d4d063b8881d3576ec3c408783e781b7a3110e65352e3a0daefa4c2047a202` |
| `c/tests/test_cuda_projection_group_abi.c` | `2e981f45d4ec4c4adc99040a638299f9c041a3af96ffcfdee9322455bf2661be` |
| `c/tests/test_cuda_projection_group.cu` | `a9a7524047865908ebfc436fbf735d5f2a836adc4a6c1d57452fb40d0544a565` |
| `c/tests/test_dory_projection_group.py` | `4914b003076cc704bb08ea48fb9eaf4b854020537af9b9e19f9bce1fff291c79` |
| `docs/experiments/dory-native/graph-fusion-candidate-g0.md` (both copies) | `d5528910466dcbe81c80ffb8ce2319c811c154112422a3d72ed0f2225b0eb225` |
