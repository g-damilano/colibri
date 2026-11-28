# Serial packed decoder: G0 and bounded G1

## Identity and scope

- Worktree: `dory-matrix-reference`; HEAD remains
  `6b2aa2fb291ac47f486240e76bf2cf6378d6e8af`.
- Depends on the existing prefill packed candidate, not grouped projections.
- Prefill-only source SHA-256:
  `0bc0b4dd0a4545edc4e7727710f073742778837142e0a3c1aeebaeb27e0288e5`.
- New serial-capable source SHA-256:
  `ed7505d8618ffbdd577dc2a077bb45c9c4f6b0c1821c040e2e990c2a20df68f9`.
- At initial G0 handoff: no main-workspace edits, builds, GPU runs, timing,
  commit, or push. The later explicitly authorized integration is recorded below.

## Feasibility and evidence

Parent reports the unchanged packed algorithm passed G3 sixteen independent
NVIDIA cases, both cache policies, batches 8/32. Reported prefill improvements
include G2 short +31% / long +22-25%, and held-out depth-2/256 from 149.60
to 191.97 tok/s at batch 8 (+28.3%) and 223.70 at batch 32 (+49.5%).
These are supplied parent results, not measurements performed by this worker.
They justify testing the same fixed-geometry integer decoder at NR=1 rather
than proposing another unproven algorithm or shared-memory/row-budget sweep.

Current serial float kernels retain runtime format and table-based block
geometry. The packed helper already emits exactly the original Q5_K/Q6_K
integer codes and scale/min values. Reusing it at NR=1 removes those geometry
operations without changing each lane's unit order, FP32 activation products,
dot grouping, accumulator updates, or XOR reduction.

Expected benefit: reduced serial integer decode/dispatch work. No serial
speedup is predicted from prefill timings. Cost is two additional packed
kernel instantiations and a cached startup selector; risk is changed compiler
register allocation, instruction scheduling, spills, or instruction-cache
pressure. NR=1 may have a different bottleneck. Parent must measure and reject
on regression before wider qualification.

## Minimal implementation

Only `c/cuda_bd.cuh` changes relative to the prefill candidate:

1. Read `COLI_CUDA_BD_FLOAT_PACKED_DECODE` once at startup; enable only for
   the exact string `1`. Unset, `0`, and other values preserve the old route.
2. Inside the existing `nr == 1` branch, before generic launch, add
   `bd_gemv_f_fixed_launch<1,113,true>` and `<1,114,true>` cases.
3. Clarify the existing static-format comment to distinguish the opt-in.

The new serial selector is independent of `COLI_CUDA_BD_FLOAT_PACKED` and
`COLI_CUDA_BD_FLOAT_STATIC`. The prefill selector's existing semantics and
multi-row routes are unchanged. As with the existing generic NR=1 route,
this also covers an `nr == 1` shared-capacity fallback with multiple sequence
rows; it does not assume `S == 1`. Other formats retain generic NR=1.

No helper, kernel body, activation layout, launch grid, shared-memory size,
gate expression, or normalization change. Gates stay FP32 and normalization
sums stay FP64. The candidate remains default-off, separate from any parent
prefill promotion and frozen grouped-projection factor.

## Focused validation

Passed a CPU-only source/identity check:

- Helper extraction SHA-256 unchanged:
  `bfa6003b67f52030bd4827a34d418eced9477c5ec9193818460ab63b38cf5ac9`.
- Asserted the exact startup flag and both NR=1 launch cases occur once and
  sit immediately before the preserved generic fallback.
- Removed only those additions and restored the comment in memory; the
  resulting normalized Git blob exactly matched the prior prefill candidate:
  `ae56c89e5ce6d08d07085b2128097197b34f1e8b`.
  This verifies every other source expression and route is unchanged.
- `git diff --check -- c/cuda_bd.cuh` passed.

The existing `c/tools/test_dory_packed_decode.py` is unchanged and remains
applicable. Its 4194304-code / 524288-scale-bit CPU check is reused by helper
identity rather than rebuilding/rerunning MSVC. The previous full-source
identity in `matrix-packed-cpu-check.json` intentionally remains the checked
prefill source; it is not relabeled as a serial runtime validation.

No serial CUDA compilation, numerical acceptance, resource check, or
performance result exists from this worker.

## Parent next command

One strict build in the parent-controlled serial queue, with the verified
MSVC environment already configured and fresh output directory:

```powershell
cmd /c c\tools\build_dory_cuda.cmd CUDA_TOOLKIT_DIR SERIAL_OUTPUT_DIR sm_120
```

Then, only if admitted, compare fresh processes with
`COLI_CUDA_BD_FLOAT_PACKED_DECODE=0/1`, holding the prefill selector and batch
factor fixed. Require exact vectors and inspect
`bd_gemv_f_packed_k<1,113/114>` resources before paired decode timing.
Parent G4/G5 prefill qualification remains independent and takes precedence.

## Authorized main integration, not promotion

Copied this report and applied only the serial-selector/launch/comment delta
to main `c/cuda_bd.cuh`. Both packed selectors remain default-off. The helper
and floating-point body are unchanged; no other main code was touched.

Source identities after patch integration:

| Identity | Value |
| --- | --- |
| Isolated raw SHA-256 | `ed7505d8618ffbdd577dc2a077bb45c9c4f6b0c1821c040e2e990c2a20df68f9` |
| Main raw SHA-256 | `5dd7123d7ade3b3cfa5145492e65d7498e78ae8207cff9dfe29f74f61793b516` |
| Both LF-normalized SHA-256 | `391731beefafe40b17684eee2c4eeff976b90ffff9ff3d7bf2048487d4a4794d` |
| Both normalized Git blob | `ac318ee0f30de87029683e59f7016eed663e43e9` |

Main has 1904 CRLF endings and the isolated source 1952, out of 2040 total
line endings in each. The raw difference is EOL-only; normalized bytes were
asserted equal, and the helper hash was rechecked. `git diff --check` passed.

Parent-reported serial results before admission to G3: strict build passed;
G1 complete vectors were bitwise equal for nine short and two long/wrapped
vectors; G2 two paired decode screens improved 26.7739 to 33.8674 tok/s
(+26.49%) at history 32 and 22.5896 to 26.9077 (+19.12%) at history 1025,
with invariant final hashes. These are parent measurements, not worker runs.
G3 and combined API gates are parent-controlled; new serial/radix main G5
consolidation remains pending. This integration does not promote either selector.
