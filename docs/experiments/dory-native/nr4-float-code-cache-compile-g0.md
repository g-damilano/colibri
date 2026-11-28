# EXP-NR4-FLOAT-CODES-G0-001: isolated compile discriminator

Source base:`89ba9f3b15d647f812e0069cea49c3e7bdb11583`.
Worktree:`dory-nr4-code-cache`; exact delta archived in
`nr4-float-code-cache-compile-only.patch`.

**Compile G0 passes; no GPU qualification or installation.**
The user-requested Dory console repair is separate and does not install this
candidate.

## Change and matched control

Compile macro`COLI_CUDA_BD_NR4_FLOAT_CODES`, default0, applies only to
PACKED,NR>1,formats113/114. The variant caches32 **unscaled FP32 integer casts**
before the row loop. No runtime selector, ABI, dispatch or shared-layout change.
Dot-expression text is identical after substituting the cached operands back
to casts; scale/min, `xa/xb`, accumulation and reduction are unchanged.

Two full strict SM120 builds use the same source/compiler/build script, with
only the compile macro differing. Both exit0 without stderr diagnostics.
Recorded build wall times are206.72/211.74s; these are CPU build costs, not
inference latency or measured transfer savings.

Default-off all four audited kernel encodings match the qualified image.
Enabled NR1 Q5/Q6 encodings also match exactly, including both TU copies.
Full DLL hashes differ; no whole-DLL equivalence is claimed.

## Allocated-code result

| NR4 format | Payload casts | Raw registers | Allocated registers/thread | Stack/local/spill instructions |
|---|---:|---:|---:|---|
| Q5_K | 128→32 | 76→78 | 80→80 | 0→0 |
| Q6_K | 128→32 | 79→80 | 80→80 | 0→0 |

Static instruction slots fall1088→984 /1144→1032, including padding.
These are not dynamic instruction/cycle/time ratios.
At fewer live rows the avoided conversions are32(nrow−1), not always96.
NR1 still performs32 payload casts and has unchanged48/46 register counts.

Static shared allocation remains1024 bytes. Dynamic shared formula and launch
geometry are unchanged. CUDA13.2.86's SM12 allocation rule rounds to256
registers/warp (eight/thread); the baseline rounding to80 is independently
observed in the matched NCU profile. Both candidates remain in that bin.
Therefore register/shared resource footprints—and their feasible-CTA limits—
are unchanged for all30 format×width×nr2/3/4 cases, including parent resource
footprints of partial-row tails. The eight measured profile cases retain
their2/1 feasible CTA limits. This is an offline equality argument, not a new
device query or a hardware ceiling.

## Checks and disposition

`nr4-float-code-cache-compile-g0.json` records build/source/DLL/encoding/dump
identities, resources and occupancy cases. CPU checks also cover96 exactly
representable signed/unsigned code values, unchanged dot expressions, macro0
default and reverse-application of the archived patch.

**Retain isolated candidate for a focused G1 proposal only.** Static work
elimination survived allocation; the initial rematerialization/occupancy
rejection conditions did not fire. This does not establish bitwise device
outputs or useful speedup. No main CUDA source, installed DLL, weights,
profile or API setting was changed by this experiment.

Next, only after an authorized idle GPU handoff: a separate actual-DLL bitwise
G1 for both formats, nr2/3/4, S2–8/tails, Q6 alignment, narrow/wide and
cancellation-sensitive/signed-zero/tiny/finite inputs; then full-model
off/on checks before any G2. The source/lease HOLD is not bypassed by this
compile pass. No promotion, recipient run or assurance-round credit.
