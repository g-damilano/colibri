# Q norm -> scale: isolated default-off integration G1

**Ready for parent build/actual-chain G1 and same-build full-model off/on G1.
Not compiled or GPU-run by this workstream. No performance claim.**

Worktree: `C:\Users\giaco\.local\share\opencode\worktree\572e73\dory-point-norm-reference`

Frozen base: `1af3c5d520790325569f32a3d5819bd95fb7194b`.
No main production changes, commits, pushes, downloads, benchmarks or heavy CPU
work. This is the only main report added for this integration.

## Qualification inherited, not rerun

Parent reports strict standalone G1 passed **280 complete-output bitwise cases,
24 invalid cases, 1,874,472 checks, zero failures**.
Standalone executable SHA-256:
`537ada4e9a1d153c54fe9d33df08008a708a1d06cceb9a50b1cd36c2175d3669`.
The three original test-only source files are unchanged. The production kernel
body is byte-identical to the qualified candidate body; a new CPU check verifies
this. A different translation unit/name still requires the new actual-DLL gate.

## Exact integration scope

- `DORY_CUDA_Q_NORM_SCALE`: parsed once at resident-state initialization;
  unset/`0` is off, `1` on, every other present value fails explicitly.
  Choice is stored in `DoryDeviceState`, not reread per layer/token.
- **Only Q per-head norm -> Q point mode 0** is substituted. The kernel uses
  actual token rows, heads and hd, contiguous `[token][head][col]`; scales are
  `[head][col]`, repeating across tokens. No hidden-width assumption.
- Exactly the tested 256-thread mapping, FP32 squares, FP64 sum/shuffle tree,
  inverse/epsilon, two FP32 normalization multiplications, then a separate
  FP32 scale multiplication. NV dispatch 1/4/16/32 is unchanged, hd<=8192.
- K norm and all RoPE/attention/KV operations remain. On the fused arm Q scale
  necessarily occurs before the independent K norm, at the old Q-norm slot;
  Q and K are disjoint resident buffers. Off/unsupported retains the original
  Q norm -> K norm -> Q point sequence.
- FFN point/norm, attention-output gate/norm, residuals, loop-boundary norms,
  logits projection/final scale, precision guards, weights, depth, context,
  cache modes, trace/readback and public existing APIs remain unchanged.
- Fused diagnostic intervals are attributed to NORM only, never double-counted.
  No graph/grouped code, allocator, cache or model format change.

## ABI and failure contract

Appends **one** function pointer at the chain ABI tail, after timing collect.
No earlier field moves. `CcDoryQNormScale` carries only token rows/heads/hd,
three offsets and epsilon. No arbitrary-stride or precision API expansion.

| Status | Meaning / resident action |
|---|---|
| DONE=1 | One kernel issued; omit both old Q helpers |
| NOT_TAKEN=-1 | Absent table, old/truncated tail or null capability, before launch; use original helpers |
| INVALID=-2 | Bad input, layout or frame; fail forward, no fallback |
| ERROR=0 | Lost context, CUDA device-selection or launch error; fail forward, no fallback |

CUDA backend validates frame/state, dimensions and int product overflow, hd
bound, finite positive/nonunderflowing epsilon, buffer device/ranges, pointer
alignment/address arithmetic and aliases before CUDA device selection/launch.
It permits exact in-place or nonoverlap, rejects shifted overlaps and output/
scale overlap, including overlapping raw pointer ranges across buffer objects.
Only the wrapper can return NOT_TAKEN in this CUDA implementation; all valid
supported inputs dispatch. HIP advertises a null tail entry. A failed launch
is passed through existing `cc_ok`, marking the chain lost. Async execution
failure is caught by the existing submit/readback path, never retried.
Unknown status values also fail resident execution rather than falling back.

### Launch and counter expectations

For A metadata-derived virtual attention layers: remove **A kernel launches per
forward batch**, not A per token in a multirow batch. Here A=96 at loops=4:
short 1936->1840 kernels/token; all-three-stage attention 2128->2032.
No changes to logical matvec counts or weight/KV bytes.

**Do not equate chain ops with launches.** This retained point adapter increments
`g_st.ops` both directly and in `launched()`. Original Q norm+point therefore
count 3 ops; fused counts 1. Expected isolated delta is **2A=192 chain ops/token**
at loops=4 (1536/8 serial tokens), versus 96 kernels/token. Counters from a
different source version must be interpreted against that source.

## Added integration tests

- `test_dory_q_norm_scale_integration.py`: seven CPU source checks; kernel body
  equality to the qualified candidate, dispatch, optional ABI/status semantics,
  pre-CUDA validation, startup selector, Q-only routing/fallback and CUDA/HIP tail.
- `test_dory_q_norm_scale_abi.c`: CPU-only mock; base/legacy/one-byte-truncated
  tail, null entry, all four statuses exactly propagated. Separate `--null`
  process tests absent table without fighting the existing cached-table wrapper.
- `test_dory_q_norm_scale_chain.cu`: **actual chain/DLL** retained norm + point
  oracle against the new tail. Same 280 shape/pattern/alias cases as standalone:
  tokens 1/2; actual 16-head hd256 plus three-head
  hd1/7/31/32/33/255/256/257/1024/1025/4096/4097/8192; normal, signed-zero,
  subnormal/min-normal, tiny and mixed-magnitude finite data; head-distinct
  scales, token repetition; nonzero offsets, full allocations/guards/scales/
  nonalias sources compared bitwise. Each fused call must increment ops by one.
  It requires the real new tail and GPU; no capability/GPU skip.
- Actual-chain test also provides **24 invalid cases**, checks no op increments,
  no lost context and unchanged data. Then the **existing backend matmul**
  `COLI_GPU_FAIL_AFTER=0` hook loses the chain; the new op must return ERROR
  without issuing an op and the chain must not resume.
  This tests already-lost handling, **not injection into the QNS CUDA launch**.
  Direct launch-error handling is source-checked through `cc_ok`; no new
  production fault-injection mechanism or destructive device fault was added.
- Device matching is source-checked; a second physical GPU is not required/
  exercised by the supplied cases. No broad model/API pass is claimed.

## Checks actually executed

From isolated root:

```powershell
& 'C:\ProgramData\anaconda3\python.exe' -B -m unittest discover -s c/tests -p 'test_dory_q_norm_scale*.py' -v
git diff --check
```

**12/12 CPU source/index checks passed** (seven new, five retained).
Tracked diff whitespace check passed with Git LF/CRLF conversion notices.
New integration files have clean trailing-whitespace/newline checks. A
whole-file whitespace assertion also encountered existing trailing whitespace
in six untouched `cuda_chain.cu` lines; no unrelated cleanup was made.
ABI mock compilation/run and all new CUDA execution remain **unexecuted**.

## Parent build/run instructions — not executed here

Use the parent's existing private MSVC setup and CUDA toolkit, isolated output
only. The existing script belongs to **this worktree**; it pushes into this
worktree's `c` directory. Do not accidentally invoke the main-workspace script.
`DORY_MSVC_SETUP` should retain the parent's qualified setup batch path.

```powershell
$root = 'C:\Users\giaco\.local\share\opencode\worktree\572e73\dory-point-norm-reference'
$cuda = 'C:\Users\giaco\AppData\Local\Temp\opencode\dory-cuda\cuda'
$out = 'C:\Users\giaco\AppData\Local\Temp\opencode\dory-q-norm-scale-integration-g1'
& "$root\c\tools\build_dory_cuda.cmd" $cuda $out sm_120
if ($LASTEXITCODE -ne 0) { throw 'DLL build failed; stop' }
```

The unchanged build script uses `--use-local-env -O3 -std=c++17 -ftz=false
-arch=sm_120 -Werror all-warnings -Xcompiler=-W3,/WX,/MD`, the current qualified
strict-warning/shared-CRT DLL recipe. No fast math or new contraction flags.
It also copies the existing toolkit's runtime DLL into the isolated output.
Parent records DLL/compiler hashes and stops on warnings/errors.

For harness builds, run from **isolated `c`**, in the parent's already-initialized
private MSVC x64 environment (the script's child environment is not exported
back to PowerShell). The GNU C mock needs no CUDA:

```powershell
$gcc = 'C:\Users\giaco\AppData\Local\Temp\opencode\dory-tools\winlibs\mingw64\bin\gcc.exe'
& $gcc -std=c11 -O2 -Wall -Wextra -Werror -pedantic tests/test_dory_q_norm_scale_abi.c -o "$out\test_dory_q_norm_scale_abi.exe"
if ($LASTEXITCODE -ne 0) { throw 'ABI mock build failed' }
& "$out\test_dory_q_norm_scale_abi.exe"
if ($LASTEXITCODE -ne 0) { throw 'ABI mock failed' }
& "$out\test_dory_q_norm_scale_abi.exe" --null
if ($LASTEXITCODE -ne 0) { throw 'Null-table ABI mock failed' }
$nvcc = "$cuda\bin\nvcc.exe"
$flags = @('--use-local-env','-O3','-std=c++17','-ftz=false','-arch=sm_120',
           '-Werror','all-warnings','-Xcompiler=/W3,/WX,/MD,/fp:strict',
           '--cudart','shared')
& $nvcc @flags tests/test_dory_q_norm_scale_chain.cu "$out\coli_cuda.lib" "-L$cuda\lib\x64" -lcudart -o "$out\test_dory_q_norm_scale_chain.exe"
if ($LASTEXITCODE -ne 0) { throw 'Actual-chain harness build failed' }
& "$out\test_dory_q_norm_scale_chain.exe" --run-q-norm-scale-chain-g1
if ($LASTEXITCODE -ne 0) { throw 'Actual-chain G1 failed; stop' }
```

Expected final marker:
`DORY_Q_NORM_SCALE_CHAIN_G1 cases=280 invalid_cases=24 checks=... failures=0`.
The injected matmul failure should emit an expected lost-chain diagnostic.
Run it in its own process, never inside a reusable model/profile process.

Then **rebuild the profiler against the isolated headers**, not an old profiler
plus a new DLL. `c/Makefile`'s `dory-profile` recipe uses `-ffp-contract=off -I.`;
run/reuse that recipe from isolated `c`, retaining the parent's loader/link
configuration. `tools/dory_profile.c` here already has `--prime-tokens` and
complete-vector output options. Preserve current accepted packed-prefill and
serial selectors identically in both arms, `GQ_EXACT=1`, `COLI_CUDA_F32T=0`,
diagnostics off, and the same model/depth/cache/capacity/token histories.
Change only `DORY_CUDA_Q_NORM_SCALE=0` versus `1` in separate startup processes.
Verify actual DLL selection/hash; old DLL fallback must not masquerade as a
candidate run.

Full-model G1: complete logits off/on (prefer byte equality, otherwise retain
abs<=1e-3/RMSE<=1e-4/cos>=0.99999999/exact top-1), loops1/4, both cache modes,
serial and supported batched rows, short and long/wrapped continuation;
headless->logits preserved. Check startup rejection for e.g. selector `2` and
`bogus`. Only after correctness, parent may run admitted balanced same-build
G2 at short/long histories with other accepted settings fixed. Expected effect
is still uncertain 0-3% planning scale, regression possible; grouping's G2
rejection is not reopened. No other fusion type or graph work is admitted.

## Exact file inventory and SHA-256

Integration delta: three tracked files **+73/-3 lines**, plus four new files
**398 lines**. The earlier three test-only files are retained unchanged.
No Makefile, build script, loader, backend matrix source or test fixture edits.
Raw on-disk byte hashes below may differ after Git newline normalization.

| File | Integration delta | SHA-256 |
|---|---|---|
| `c/cuda_chain.cu` | +37; include, preflight/adapter, CUDA/HIP tail | `a086de7126afad6f93f7eeac09634d39808232d27fa60e271229aa1c67b374ea` |
| `c/cuda_chain.h` | +20; descriptor/statuses, tail, wrapper | `a5c5abd486e84face9f2724fd785b794d5bae42bda03c9acb1adc8fb8bdddd7b` |
| `c/dory_cuda_resident.h` | +16/-3; selector/state and Q-only routing | `2b447b532dd81d202e157544f6a499a40e0afeae8fdd4668b6e1b74bd475b96e` |
| `c/dory_cuda_q_norm_scale.cuh` | new 65 lines | `e0927e60b7b2d446301acfe2213cd2eb18f42d68953bfb6d11214fff15a736cb` |
| `c/tests/test_dory_q_norm_scale_abi.c` | new 44 lines | `0d7a2d766f7bccee63a9332b09f25a32c80486cecf6f2f4083f9877dd7dc8ed7` |
| `c/tests/test_dory_q_norm_scale_chain.cu` | new 184 lines | `892770abb43029bdd2bc106a6a6a9fdab41b525b8f4842ef1be54ef1d6296596` |
| `c/tests/test_dory_q_norm_scale_integration.py` | new 105 lines | `9e06dd4432752eb7e072a9027b243caa06314b4f624290721167b9fc95091990` |
| `c/tests/dory_q_norm_scale_candidate.cuh` | retained original 106 lines | `7ed4a2275c11277cdca90b5c8116017accbed753af5ed5d2553ada344ef9b1b8` |
| `c/tests/test_dory_q_norm_scale.cu` | retained original 168 lines | `a5df2866c1ad1513308e36b0f463a135359c4ff67aa0e3d3b18288b910a54625` |
| `c/tests/test_dory_q_norm_scale_source.py` | retained original 86 lines | `f4cc1019bc91f1f29366264dac4557ff0b599a5a01338ff3c97693cbc46200dc` |

Retrieve the exact tracked patch with `git diff -- c/cuda_chain.cu
c/cuda_chain.h c/dory_cuda_resident.h` from the isolated root; new-file contents
are the separately enumerated files above. All earlier standalone files and
base source remain available for independent qualification.
