# EXP-NR4-FLOAT-CODES-G1-PREP-001 — CPU inputs, device HOLD

## Result and scope

Prepared deterministic binary inputs for the isolated M14 candidate from
`245432b2f7fe50eea96439dba552812fca098c11`. No kernel/production/default/
installed-runtime changes; no CUDA import, DLL load, device query or execution.
This is **G1 preparation, not a G1 correctness pass**.

`nr4-g1-fixtures-cpu.json` records 128 cases: 124 expected launchable,
four expected dispatch rejections. `nr4-g1-fixtures-tests.json` records
12 passing tests/19 subtests, including the existing compiler audit tests.
Every binary payload was regenerated and checked byte-for-byte, in addition
to SHA-256/length checks. Corruption, overwritten destinations and manifest
claims of device qualification are rejected.

The generator is `c/tools/dory_nr4_g1_fixtures.py`; its test module is
`c/tests/test_dory_nr4_g1_fixtures.py`.
The corpus is reproducible, private and not checked into Git. Current private
directory: `Temp/opencode/dory-nr4-g1-fixtures-v2`.
Its manifest binds the generator, unchanged CUDA source, compile receipt and
exact candidate patch. No golden CUDA output is fabricated.

## Inputs and coverage

- Both ordinary GGUF storage formats: Q5_K/113 (176 bytes/256 weights),
  Q6_K/114 (210 bytes/256 weights). Packed is a decoder, not another layout.
- Widths 256/512/**768**/2560/4096/7168 crossed with S1–8 for both formats.
  Output counts 1/7/9 include partial eight-output groups.
- Assumed-device width boundaries 5376/5632, 7424/7680, 11008/11264,
  22272/22528, plus exact synthetic shared-cap boundaries and one byte below.
  Runtime nr1/2/3/4 and live tail counts1/2/3/4 occur. Runtime nr2/3 still
  instantiate template NR4. NR1 is an unchanged-code control.
- Assumed 99 KiB dynamic budget is a **scenario**, not a fresh device query.
  Production uses its queried opt-in budget; synthetic caps test dispatch
  bookkeeping, not production performance.
- Signed zero, FP32 subnormal/minimum normal, cancellation-sensitive
  alternating signs, finite small/large inputs, and mixtures. Activations
  are stored as IEEE bit patterns, not text conversions.
- Zero/all-one/mixed code payloads; positive/negative/zero/subnormal/maximum
  finite half scales/minima. Q6 odd/even block alignment is explicit.
  Values are bounded to avoid overflow in these dimensions.

Raw little-endian files hold `W[O,rowWords]` and `x[S,I]`; output is
`y[S,O]`. `rowWords=ceil(logicalRowBytes/4)`, rounded per **row**, not block.
Unused row padding is deliberately 0xA5, no trailing guard. This tests the
packed off/on pair, whose helper needs no extra word.
If adding an original generic-decoder comparison, provide an explicit extra
accessible guard word **without changing rowWords**: its Q6 scale load can
read past the final logical row. Do not send padded fixture rows directly to
an upload ABI that expects tightly packed GGUF rows.

Patterns rotate across shape blocks rather than multiplying all factors.
This is a focused falsification corpus, not exhaustive numerical coverage,
a performance DoE, a held-out confirmation set or a CPU CUDA-dot oracle.

## Future G1 admission and execution contract — not implemented/executed here

1. Obtain owner-authorized exclusive idle GPU ownership. Observe user work
   preservation and complete interval/cleanup evidence. A sampled idle
   snapshot does not release HOLD.
2. Build/review a fixture-consuming runner with explicit device/stream and
   exact compiled-kernel/backend identity. The current input generator has
   **no GPU execution option**. The runner is remaining work.
3. Verify corpus manifest hashes and candidate patch/source/compiler identity.
   Reference compile macro0 DLL SHA:
   `f975bf6c7f09d244f7deb36174cb9c96899232934ef7db1244e90e151db7bbb8`;
   candidate macro1:
   `47ef04c80ca89849c7f2982165d27d988a562743088fbbfbc715d3bf5f480f31`.
   A new runner compiling internal kernels must receive its own code-identity
   proof; linked DLL presence alone is not dispatch evidence.
4. Force the **float** path (`force_float=1` or direct float launcher).
   In fresh processes set `COLI_CUDA_BD_FLOAT_STATIC=1`,
   `COLI_CUDA_BD_FLOAT_PACKED=1`, and
   `COLI_CUDA_BD_FLOAT_PACKED_DECODE=1` explicitly. Selectors are cached.
   Record actual runtime nr, live tails, grid, shared bytes, template,
   queried budget and any injected cap. Reject unsupported cases before launch.
5. Check launch errors **and synchronize**; a successful host return or
   attempted opt-in attribute raise is insufficient.
   Compare every output byte for macro0 versus macro1; independently reject
   NaN/Inf even if bits match. Any mismatch stops G1, preserves buffers and
   dispatch receipts, and returns to analysis. Numerical gates
   (absolute≤0.001, RMSE≤0.0001, cosine≥0.99999999, exact top1) remain
   required; zero-norm cosine is undefined, so signed-zero cases use exact
   bits/finite checks rather than fabricated cosine values.
6. Only a device G1 pass can admit expanded full-model off/on checks with
   original weights, both cache modes, depth/context controls and invariants.
   G2 remains separate, balanced and noise-qualified. No timing, promotion,
   installation or recipient campaign is admitted by these CPU fixtures.

## Learning and transfer

Prediction is categorical: fixtures should cover the recorded dispatch and
preserve bytes; CPU checks support that claim. Device prediction error remains
null because no device observation exists. Static 128→32 conversion reduction
is not a throughput prediction.

M14 remains conditional on format, row geometry, exact cast semantics and
allocated-code/resource feasibility. Recipients can reuse the fixture
construction/dispatch plan only after mapping their actual source and ABI;
recipient campaigns and measured search-cost savings remain deferred.
NO_CHANGE remains the installed choice.
