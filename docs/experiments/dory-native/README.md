# Native Dory implementation qualification

This directory records work against the original NVIDIA Q5_K_M GGUF. It is
not a claim that Dory inference works. No installed Colibri files are changed.
The reference repository is read-only; build artifacts live outside it.

## Gates (in order)

1. Record exact source identities, native Windows toolchain and original
   checkpoint identity. Run upstream `make check` before engine changes.
   Diagnose baseline failures separately; do not label skipped tests passing.
2. Inventory actual GGUF metadata and every tensor. Reconcile attention/FFN
   sublayers with reference code, including normalization and learned scales.
3. Document reusable storage, quantization, recurrence, CUDA and serving code.
   Similar architecture names do not establish computational equivalence.
4. Import in link mode. Check absolute original path, unchanged hash, full
   tensor/shape validation and malformed-file rejection.
5. CPU milestone: run actual checkpoint token IDs through native Colibri C
   operations and independently built NVIDIA reference. Compare all logits,
   finiteness, absolute/relative errors and top token across multiple tokens
   and loop counts. Record tolerances before the comparison. Synthetic unit
   tests alone do not qualify this milestone.
6. CUDA: compare all logits with CPU and reference on the same inputs. Test
   explicit backend selection and reject silent CPU fallback.
7. Depth/cache: test loops 1-4; per-loop and last-loop cache modes; causal and
   sliding-window boundaries; reset; chunking semantics and capacity errors.
   Last-loop caching overwrites the current chunk, not previous-token history;
   its chunk-dependent semantics must not be mistaken for per-loop semantics.
8. Dispatch/API: imported model selects the Dory engine; verify non-streaming,
   streaming completion, cancellation, stop handling and request isolation.
9. Re-run baseline tests and available family-specific oracles; report model
   fixtures/dependencies unavailable rather than implying full-model coverage.
10. Separately qualify tool-choice, argument validity, tool-result continuation
    and autonomous multi-turn use. Successful text inference is not tool
    calling qualification.

## Sources and tools

Initial source identities:

- Colibri `e479104ae01bdc40ce81e675299b1d230891b321`,
  branch `feature/dory-native`, clean before this work.
- NVIDIA reference fork `8481bd0fde646c3f0423cd09320fe9b85b5fb0a5`,
  clean before this work. This is newer than the model card's
  `98a74c97ea09ac72f6ceda1559808fc0a2f447ce`; use the recorded local revision,
  including its standard-RoPE and precision-policy corrections.
- Checkpoint SHA-256
  `96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0`
  matches NVIDIA's published checksum.
- Portable w64devkit 2.11.0 downloaded to the approved OpenCode temporary
  directory. Download SHA-256 verified:
  `54c2bb9962e8a30c8270e34c5efc3d5fee579f53087fa7d435b95fbba2af7b2b`.
- Isolated temporary Python 3.14.9 venv: CMake package 4.4.5, Ninja 1.13.2,
  NumPy 2.5.5. The CMake executable reports 4.4.4; GCC reports 16.2.0,
  target x86_64-w64-mingw32, GNU Make 4.4.1. No global PATH changes.
- CPU: AMD Ryzen Threadripper PRO 9955WX, 16 cores/32 threads,
  136,606,670,848 bytes system RAM. See `environment.txt`.
- NVIDIA RTX 5080, driver 610.88, 16,303 MiB reported VRAM. Driver supports
  CUDA 13.3; a CUDA toolkit was not found on PATH (not proof it is installed).

## Baseline commands

With temporary toolchain/venv `bin`/`Scripts` prepended to process PATH:

```
make -j4 check PYTHON=python
```

Full output: `baseline-check.log`. Outcome must be recorded after completion.

Reference configuration uses Ninja, Release, CPU only, no server, no UI, no
OpenSSL. Initial build request for `llama-cli` failed: this revision does not
have that target. Build `llama` and use an external test-only API harness
instead. See `reference-configure.log`, `reference-build.log` and
`reference-library-build.log`. No inference server is required.

## Predeclared CPU comparison limits

Before native forward-pass results are available: compare every logit at
each position, require finite results and exact top-1 agreement, max absolute
error <=0.2, RMSE <=0.025, cosine similarity >=0.99999. Record scaled relative
error as well (near-zero logits make unscaled relative error uninformative).
These initial limits allow the NVIDIA CPU kernel's Q8_K/BF16 activation
rounding versus Colibri's decoded-weight FP32 matvec. They are not a claim
of bit identity. If they fail, diagnose intermediate states and matrix
precision rather than silently loosening limits. Controlled synthetic FP32
tests should use tighter limits.

`c/tools/dory_compare_logits.py` enforces these gates and records both input
hashes. Reference output files are temporary, not duplicate checkpoints.

## Verified preparation results

- Native NVIDIA library and external logit harness: built successfully.
- Original checkpoint through reference at loops 1, 2 and 4, `per_loop`,
  token IDs `1 2 3 4`, F32 KV, one-token calls: all 12 complete logit vectors
  finite; checksums and top tokens in `reference-results.json`.
- `python c/tools/test_dory_schema.py -v`: 4 tests PASS, including removal
  of each of the 507 expected tensors.
- `python c/tools/test_dory_compare_logits.py -v`: 5 tests PASS, including
  rejection of non-finite/truncated arrays and same-file comparison.
- Storage/platform baseline with configured native toolchain:
  `python -m unittest -v tests.test_gguf_reader tests.test_gguf_wide_values
  tests.test_gguf_split_path tests.test_makefile_platform` from `c/`: exit 0.
  Initial attempt omitted the process PATH and failed to find the compiler;
  correcting PATH and CC fixed that environmental failure.
- Full upstream `make check` remains pending. No existing engine source
  has been changed while that baseline runs.

Raw `.log` files are retained locally in this directory (the repository
ignores logs). The compact JSON evidence is versioned. These preparation
results do not satisfy the native Colibri CPU forward-pass milestone.
