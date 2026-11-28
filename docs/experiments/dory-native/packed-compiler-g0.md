# EXP-PACKED-COMPILER-G0-001: existing-image compiler audit

Baseline:`05cef55a6859ba5ec9ad4d52e0e2523227a7c7ca`.
Requirements: ROADMAP R1/R2/R3/R4/R6/R9.

## Outcome

**Reject H-Q6-ROLL before implementation: the compiler already performs the
proposed aligned-word reuse.** Deprioritize the unproven “remove32 live
registers” interpretation of`wv[32]`. Generate a distinct, bounded **NR4
code-to-float conversion reuse** discriminator; no candidate is implemented
or GPU-admitted in this increment. NO_CHANGE remains incumbent.

Evidence:`packed-compiler-g0.json`, `packed-compiler-g0-tests.json`.
**6 tests/4 subtests pass**;4 generated functions/two identical SASS copies each,
plus7,296 byte-reconstruction checks across456 source units.
Builds0/GPU runs0/installed mutations0.

## Artifact and profile identity

- Serial DLL`1233173a…` exactly matches`matrix-serial-packed-counters.json`
  and the installed qualified DLL. The private copy was inspected offline;
  no DLL was loaded for inference.
- Historical prefill DLL`e6c47289…` exactly matches
  `matrix-packed-prefill-counters.json`. Its complete DLL is **different**.
  Nevertheless NR4 Q5/Q6 instruction encodings are identical to the current
  image:1,088/1,144 128-bit instruction slots, or2,176/2,288 **64-bit words**.
  Registers agree with the matching profiles. This supports static code/
  resource reuse, not whole-DLL/module-constant/runtime equivalence.
- Both matching definitions in the current image have identical encodings.
  Thus translation-unit dispatch ambiguity does not change these code findings.
- Main`c/cuda_bd.cuh` is unchanged from qualified`1af3c5d5`.
  Source/profile/tool/input digests are preserved in the receipts.

NVIDIA cuobjdump/nvdisasm13.2.86 were downloaded as checksum-verified temporary
redistributables, matching the existing toolkit release13.2.2. No installer,
driver change, NVCC invocation or GPU process was used. Raw PTX/SASS/cubins
remain private; no binaries or weights are published.

## Q6 result: source references are not executed loads

Source:`c/cuda_bd.cuh::bd_ldu`, `bdf_decode_packed`.
For block`b=u>>3`, byte base`B=210b`, group`g=u&7`:

- low stream:`B+(g>>2)*64+(g&1)*32`;
- high stream:`B+128+(g>>2)*32`;
- each stream reads eight consecutive four-byte groups.

Even blocks are aligned:8 words per stream. Odd blocks are halfword-offset:
16 **source references**, but only9 distinct aligned words per stream.
Lane traversal`u+=32` preserves group and block parity.

PTX retains the apparent repeated loads. Allocated SASS instead contains,
for **both NR1 and NR4**, two straight-line streams with offsets
`0,4,…,28` loaded once each and a predicated`+32` load. That is8 aligned/
9 unaligned loads per stream, **already the rolling-reuse target**.
Independent source/address review maps the bases to low/high payload and the
predicate to block parity. The recognizer checks address-register versions,
predicate versions and absence of intervening branch/call control flow.
It is scoped to these manually mapped SM120 bodies, not a generic CFG theorem.

The source-layout oracle checks widths256/512/2560/4096/7168, all groups,
both available block alignments, metadata loads and final padded rows.
Odd high-stream aligned loads may include existing scale bytes but require
no next-block payload; even final`d` loads use the established whole-word row
padding. No speculative tenth-word preload is justified.

**Cancel Q6 rolling-load patch, compile, G1 and G2.** Reopen only if a different
compiler/ISA/dispatch actually emits redundant aligned loads. The earlier
~5.24% traced-ROI Q6 budget is not a new gain or hardware ceiling.

## Liveness and conversion findings

| Specialization | Allocated registers | nvdisasm peak live GPR | Static slots | Payload conversions |
|---|---:|---:|---:|---:|
| NR1 Q5_K | 48 | 46 | 472 | 32 |
| NR1 Q6_K | 46 | 43 | 536 | 32 |
| NR4 Q5_K | 76 | 74 | 1088 | 128 |
| NR4 Q6_K | 79 | 76 | 1144 | 128 |

All four report stack/local0 and no LDL/STL spill instructions.
PTX has32 textual code-value live intervals, but virtual registers are not
allocated physical registers. SASS schedules extraction/conversion with math;
NR1 Q5 also uses eight direct byte-conversion instructions. Source`wv[32]`
therefore does **not** establish32 removable physical registers.
Peak live GPR versus allocated-register differences are not spare capacity.

The distinct positive finding is repeated conversion: NR4 PTX has32 code
sources, each converted four times. SASS confirms128 payload conversions
(Q5 has two additional scale conversions; Q6 scales use separate signed-byte
conversions). Integer-to-float work survives allocation, unlike Q6 duplicate
loads.

These are **static full-four-live-row body** counts. Runtime`nr` can fall to3
under shared-memory limits, and tail blocks can have fewer live rows
(`bd_gemv_f_launch`, `bd_gemv_f_body`). A cache would target at most96 duplicate
conversions per32-weight unit; savings at n live rows are32(n−1), not96
unconditionally and not a whole-model dynamic instruction count.

## Minimum next discriminator: H-NR4-CODE-FLOAT-CACHE

**Conditional CPU-only compile G0**, not GPU/G1 admission:

1. Isolate a default-off NR>1 packed113/114 variant. Cache only`(float)code`
   once before row consumption; do not cache scaled/dequantized weights.
   Q5 codes0…31 and signed Q6 codes−32…31 are exactly representable in FP32.
2. Keep each row's four-product grouping, `a/b/xa/xb` update order, scale/min
   expression, contraction policy, ascending units and XOR reduction unchanged.
   Do not simplify Q6 zero minima or trade precision/context/depth/cache.
3. Compile with the same pinned compiler/strict build flags and SM120 target,
   then inspect **allocated SASS**, not only PTX.
4. Stop NO_CHANGE if allocation rematerializes conversions or code is unchanged.
   Reject spills or reduced feasible CTA occupancy across measured shapes and
   nr2/3/4/tails. Raw register increases alone are not an occupancy diagnosis:
   compare allocation granularity and actual dynamic-shared limits together.
5. Require unchanged NR1 code or a fully explained deviation; no decode
   optimization is predicted. Do not launch GPU checks from a compile script.
6. Only if executed conversion work really falls at acceptable resources,
   propose focused bitwise G1 at signed/range/tail/row cases. Existing GPU
   ownership, numerical and later API/regression gates still apply.

Gain direction remains unknown: retaining32 float codes can worsen scheduling/
resources. The historical conditional scenario—Q5 kernels1.1× faster yields
~+4.23% decode/+5.66% prefill traced-ROI throughput—is **not** a prediction for
this prefill-only mechanism. No conversion-count-to-time scaling is used.
Compile/proof cost is small relative to a new broad GPU campaign; lifecycle
cost on a shared backend is moderate. NO_CHANGE and partial-row adverse cases
remain mandatory alternatives.

## Audit preparation failures and reproducibility

- Formatted historical/current SASS hashes initially differed. All instruction
  bits matched; formatting/header identity is not code identity.
- Strict liveness binding initially rejected nvdisasm's omission of12/15
  trailing padding NOPs. The repair requires an encoding-identical prefix and
  **NOP-only** omitted tail; arbitrary missing instructions still reject.
- One negative unit fixture changed text but retained synthetic encoding words;
  repaired the fixture to alter a word. No CUDA correctness failure occurred.

PTX is extracted by exact function from the aggregate dump; both copies must
agree after basic-block ordinal normalization. Encoded nvdisasm liveness is
bound to the same function's instruction bits. Actual consumed aggregates and
derived slices are hashed, closing the initial loose-slice attribution gap.

Reproduce offline using the pinned tools on the profile-matched DLL:
`cuobjdump --dump-sass/--dump-ptx/--dump-resource-usage --function <four symbols>`,
extract the cubins, and run`nvdisasm --cuda-function-index 983,987,991,995
--life-range-mode count --print-instruction-encoding` on current cubin2.
The emitted JSON records the exact symbols and private dump hashes.
Then run`python c/tools/dory_packed_compiler_audit.py --help` and the scoped
test command from`packed-compiler-g0-tests.json`.

## Transfer and frontier

Shared backend: decoder/row scheduling and exact conversion reuse may apply to
recipients **only** if their actual dispatch uses these packed formats and
multirow float kernels. NR1, other formats, quantized activations and expert
contention are not eligible by analogy. Inspect recipient SASS first: PTX alone
would have admitted an already-optimized Q6 load change here.

No recipient campaign, measured search-cost saving or prediction error.
Native/HTTP latency and physical source/lease qualification remain held;
matched hardware ceilings and global convergence remain unproven.
