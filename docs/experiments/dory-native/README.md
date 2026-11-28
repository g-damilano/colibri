# Native Dory implementation qualification

This directory records bounded CPU/CUDA, state, API and tool qualification
against the original NVIDIA Q5_K_M GGUF, with the limitations stated below.
The qualification experiments do not change installed Colibri files.
The later user-authorized, backed-up integration is documented separately in
[`INSTALLED-INTEGRATION.md`](INSTALLED-INTEGRATION.md).
The reference repository is read-only; build artifacts live outside it.

Current work: [`STATUS.md`](STATUS.md) and
[`PERFORMANCE.md`](PERFORMANCE.md) track the architecture-general GPU-resident
optimisation effort. Fresh CUDA compilation/execution is now qualified; the
opt-in serial resident inference path now passes tiny/original-checkpoint
state and NVIDIA/CPU numerical gates. API/performance qualification and
production readiness remain separate gates. Opt-in batched prefill now passes
state, NVIDIA final-logit and serving gates while explicitly keeping last_loop
token-major; measured short-prompt performance and limitations are in
`batched-prefill-performance.json` and `PERFORMANCE.md`.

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
- At this earlier checkpoint, full upstream `make check` was pending. No existing engine source
  has been changed while that baseline runs.

Raw `.log` files are retained locally in this directory (the repository
ignores logs). The compact JSON evidence is versioned. These preparation
results do not satisfy the native Colibri CPU forward-pass milestone.

## Baseline failure diagnosis

The first full `make check` exited 2 during DeepSeek-V4 unit-test compilation:
w64devkit deliberately omits LTO, while `Makefile.deepseek-v4` defaults to
`-flto`. The portable Colibri CPU engine built, and the environment registry
check passed (873 entries), but no full-suite pass can be claimed.

Resuming `make -j8 test LTO=0` fixed compilation and exposed unresolved
references in the Windows DeepSeek-V4 GPU test object. The unit-test link
depends on LTO removing unused GPU functions that refer to unlinked runtime
units. Do not change unrelated model implementations to mask this.

Selected alternative: checksum-verified WinLibs GCC 16.2.0, POSIX threads,
MinGW-w64 UCRT 14.0.0, release 3, with LTO support, installed only in the
OpenCode temporary tooling directory. Archive identity:
`winlibs-x86_64-posix-seh-gcc-16.2.0-mingw-w64ucrt-14.0.0-r3.zip`,
SHA-256 `3c69305081e4a647144339a936244fcf7d3d9e558319e1ad7be2cd2886d4b6a1`.
Its baseline result must be recorded after the build.

WinLibs completed the C unit-test suite. Four initially failing binaries were
still the old w64devkit build: make did not rebuild those forced-ISA targets
when the compiler changed. A direct probe proves the old scalar `fmaf` differs
from hardware FMA; WinLibs agrees with hardware and the software oracle.
See `fmaf-probe-results.json`. Force-rebuilding those four targets repaired
the C baseline without changing existing model source or weakening tests.

The subsequent Python run reached 3,756 tests but had 8 assertion failures
and 9 errors (740 skips). Diagnoses: inherited `OMP_NUM_THREADS=8`; recursive
make's forced CC leaking into platform-mocking tests; default Windows cp1252
decoding of UTF-8 source; and the virtualenv Python redirector's child PID
not matching the actual interpreter PID. Recheck using the base Python
executable with the isolated venv's site-packages on process-only PYTHONPATH,
`PYTHONUTF8=1`, and no inherited CC/MAKEFLAGS/MAKEOVERRIDES/OMP_NUM_THREADS.
The eventual clean-environment result is recorded in the regression gate below.

One further baseline issue was a Windows fixture teardown race: three
`test_setup_flow.ServerControl` cases could finish while `serve.log` remained
locked. The fixture now tracks and waits for its actual child handles and
requires bounded successful deletion of its own log before removing the
temporary directory. No assertion is skipped or suppressed. The complete
ServerControl class passes: 10 tests, 28.407 seconds (`baseline-server-cleanup.log`).
The subsequent full Python suite passed with this test-only repair.

## Link import qualification

The `dory` import profile validates the complete metadata/tensor contract.
It does not map Dory to another architecture or engine. Copy mode is refused.
The original file is read in place; tokenizer and configuration sidecars go
in a temporary development model directory, not beside the installed model.

Actual original-GGUF link import: exit 0. Independent verification re-read
the source header, compared imported config, checked sidecar JSON and
recomputed the original SHA-256. `link-results.json` records PASS and zero
copied weight bytes. Dispatch and inference remain separate gates.

## CPU forward-pass milestone: controlled FP32

Implemented `c/dory.h` and the low-level `c/dory.c` runner. It loads the
original GGUF with existing checked read-only storage and decoders, retains
packed weights in RAM, and computes Dory's own graph on the CPU. No alias,
llama library or inference server is linked into the native runner.

Build and synthetic/error-path tests:

```
make dory-check
```

Use an LTO-capable native MinGW compiler on Windows for the broad suite.
Dory's target explicitly uses `-ffp-contract=off` for separate graph
operations; the shared dot primitive retains its explicit SIMD FMA.

Low-level token-ID runner (not yet chat/API serving):

```
c/dory MODEL.gguf logits.f32 2 per_loop 1 2 3 4
```

The first attempted comparison with NVIDIA's default quantized CPU kernels
FAILED (`cpu-initial-comparison.json`). NVIDIA rounds activations to Q8_K
or BF16 for those kernels. Small roundoff differences cross activation
quantization thresholds and propagate through the graph. Merely matching
operand rounding and integer group sums did not qualify that mode; those
experimental paths were removed rather than shipped as verified.

To independently test architectural computation, the test-only NVIDIA
runner supports `--f32-weights`: GGML, not Colibri, decodes the **same
original checkpoint's matrices in RAM**, then NVIDIA's unchanged Dory graph
runs with FP32 matrix inputs. No converted checkpoint is written.
Colibri continues to read the original packed rows, decoding them through
its own existing primitives. Both use F32 KV and single-token calls.

The FP32 controlled comparison uses **stricter** limits than the initial
mixed-precision attempt: max error 0.001, RMSE 0.0001, cosine >=0.99999999,
all finite and exact top-1 agreement. `cpu-checkpoint-acceptance.json`
records a PASS for depths 1,2,3,4: 16 positions, **2,097,152 logits**,
worst absolute error 0.000130176544. Binary, source and checkpoint hashes
are included. This establishes a numerically verified FP32 CPU forward
pass, not parity with NVIDIA's default activation-quantized kernel path.

`tiny-cpu-acceptance.json` separately covers depths 1-4 and both per-loop
and last-loop caching, with six positions and a two-token sliding window.
All eight cases pass against NVIDIA; worst error below 1.6e-7.
Native C gates cover normalization, physical/virtual/cache index separation
and invalid capacity. Seven native subprocess tests cover finite forward,
source preservation, invalid depth/cache/token, shape, non-finite metadata,
capacity and truncated-file refusals.

Reproduce the actual-checkpoint test with `c/tools/dory_cpu_accept.py`
(`--native`, `--reference`, `--model`, `--out`); it requires NumPy only for
comparison, not for native inference. The reference harness is compiled
against the recorded reference revision's public and internal headers,
with the `llama` static library and its GGML libraries. It is test tooling,
not a runtime dependency of Colibri.

## Depth/cache and regression gates

The native engine executes one token per step, including prefill. Thus
`last_loop` follows the NVIDIA single-token-chunk semantics; multi-token
batched reference prefill equivalence is not claimed. Prefill optimization
must preserve this explicitly selected semantic contract.

`cpu-state-acceptance.json` and `cuda-state-acceptance.json` each cover
depths 1-4 and both cache modes using the sliding-window fixture:
independent interleaved states, bit-exact replay after reset, reset followed
by a different prompt compared to fresh state, thread-count invariance,
invalid-token/capacity errors without position advance, and exact allocated
KV bytes. Per-loop cache grows with depth; last-loop cache stays constant.
The NVIDIA tiny-fixture logit gates separately check causality across the
two-token sliding-window boundary. `make dory-check` includes the state gate.

`make-cpu-checkpoint-acceptance.json` confirms that the Makefile-built
`c/dory.exe`, not just the manually compiled binary, passes the original
checkpoint at all four depths.

Full native Windows Python regression: **3,762 tests, OK, 740 skipped**,
521.709 seconds (`regression-python-final.log`). Skips are not passes and
do not establish numerical coverage of other full-size checkpoints.
This run includes the Windows fixture cleanup and Makefile dependency
repairs; later serving/tokenizer changes require another regression gate.

## Text-tokenizer gate

The GGUF declares `tokenizer.ggml.pre=pixtral`. NVIDIA maps this to Tekken:
case-aware letter splitting without contraction suffixes, single digits,
and ignore-merges. The generic importer previously fell back to GPT-2 for
this name, which is not valid for Dory. The explicit mapping now reuses
Colibri's case-aware tokenizer with a distinct single-digit Tekken mode.
It does not change the existing `tekken-num3` mode.

`tokenizer-acceptance.json`: exact native/imported token IDs against NVIDIA's
vocabulary-only tokenizer for 12 cases, including numbers, contractions,
multilingual text, combining marks, emoji, whitespace and chat/tool markers.
Both runners use `add_special=false, parse_special=true`, matching the GGUF's
explicit no-automatic-BOS policy. The reference tokenizer harness uses the
same w64devkit C++ ABI as its static libraries; attempting to link them with
the newer WinLibs C++ runtime failed and was diagnosed as an ABI mismatch.
Existing Tekken-num3: encode/decode 99/99 each. Existing o200k: 40/40 each.

## Native dispatch and serving

The `dory` family selects `c/dory.exe`, never an architecture alias. Serving
uses the existing `openai_server.py` gateway and `serve_codec.h` transport.
The engine accepts the gateway's `SNAP`, `SERVE=1` and dense cap sentinel `0`.
`coli run` uses the registry's gateway path rather than a second generation
implementation. Its plain text prompts use Dory's own ChatML template.

Serving configuration:

- `DORY_LOOPS=1..4`; unset uses the original GGUF value (4).
- `DORY_KV_CACHE=per_loop|last_loop`; unset uses GGUF metadata.
- `CTX` defaults to 2048; `THREADS` defaults to 8.
- `COLI_CUDA=1` explicitly requests CUDA matrices; it requires a CUDA-linked
  executable, an adjacent Colibri backend DLL, and `GQ_EXACT=1`.
- One admitted request / KV slot. Every request resets the state; no prefix
  reuse is advertised. Multi-slot execution, grammar, vision, audio,
  logprobs, pins and batched prefill are not implemented.
- Cancellation and STOP are checked between native token steps, including
  prefill. EOF ends the engine. EOS and `<|im_end|>` end generation.
- The gateway owns UTF-8 incremental decoding, HTTP SSE, user stop strings,
  request scheduling and API response shapes.
- At the initial text-serving milestone tools were explicitly rejected.
  The separately qualified tool adapter described below now supersedes that
  restriction; successful text generation alone was not counted as tool coverage.

`template-acceptance.json` records 40 byte-exact comparisons with the actual
GGUF Jinja template (text-only histories, thinking toggles, medium effort,
reasoning-history truncation and generation-prompt toggle).

`cpu-serve-protocol-acceptance.json` and `cuda-serve-protocol-acceptance.json`
both PASS on the original checkpoint: token streaming, a different prompt
followed by exact replay, cancellation after the first emitted chunk,
recovery after cancellation, STOP acknowledgement and natural EOS (`OK`).
Both use depth 1 and context 128; numerical depth 1-4 coverage is separate.
`cuda-default-depth-serve-acceptance.json` repeats the complete protocol gate
without `DORY_LOOPS`: the engine reports and executes the GGUF default of
four loops, with the same successful replay, STOP, cancellation and EOS checks.

`cpu-api-acceptance.json` and `cuda-api-acceptance.json` both PASS through
the real existing HTTP gateway: `/health` identifies `dory`, `/v1/models`,
non-streaming and streaming `/v1/chat/completions` agree exactly, `[DONE]`,
repeated-request isolation, user stop string with `finish_reason=stop`,
raw `/v1/completions`, and explicit HTTP 400 for unqualified tool requests.
These are the initial text-only milestone captures, before enabling tools.
The temporary API process and its engine are stopped after each gate.
Windows log release is awaited with a bounded deadline; the runner launches
the real base Python executable rather than a venv redirector PID.

Post-integration regression initially found seven failures (3,767 tests,
723 skipped). Five were newly required registry contracts: conversion guard,
context-variable visibility, generic segment fixture inventory, setup CUDA
object inventory and tuning-renderer inventory. These were repaired without
removing the contracts. Dory's generic `fixture/` segment entry is a contract
fixture only, **not** a production snapshot/restore adapter; actual Dory
state coverage remains the native state harness.

Installing Jinja enabled 17 previously skipped cases and exposed two unrelated
template checksum failures from Windows `autocrlf`. Canonical LF bytes match
both pinned upstream SHA-256 values exactly. The checksum tests now normalize
only CRLF to LF; fixtures and pinned hashes are unchanged. The focused set
covering all seven failures passes: 45 tests (`regression-serving-repairs.log`).
Subsequent full regression outcomes are recorded below.

The C rerun first stopped before executing tests because `python` resolved to
Windows' Store alias. Passing the real base Python executable fixes that.
The subsequent run exposed one stale C expected-family list (10 vs 11 generic
Segment fixtures); after adding Dory to that list, **full `make test-c` PASS**,
including all 11 generic conformance fixtures and existing family kernels.
Evidence: `regression-c-serving-final.log`.

The second full Python run reduced the failures to one packaging contract:
Dory was listed in the CUDA build table but not the Windows CUDA bundle.
Source build/upload/package checks now include it. Dory is explicitly
CUDA-only in those backend checks; it does not falsely claim Vulkan support.
The release-version guard records that existing v2.2.0 bundles lack Dory.
Package-contract focused tests pass (5 tests).

Final post-tool-integration Python regression: **3,770 tests, OK, 723 skipped**,
553.781 seconds (`regression-python-tools-final.log`). The 17 fewer skips
relative to the earlier baseline come from installing Jinja in the isolated
test environment, not from dropping checks. All previously exposed registry,
package and canonical-template-hash failures are repaired.

Example development-only PowerShell launch after link import:

```powershell
$env:COLI_CUDA = '1'
$env:GQ_EXACT = '1'
$env:DORY_LOOPS = '4'
python c/openai_server.py --model C:\path\to\dory-link --engine C:\path\to\dory.exe --host 127.0.0.1 --port 8000
```

For CPU, use the Makefile-built `c/dory.exe` and `COLI_CUDA=0`.
Neither command needs NVIDIA's reference runner or another inference server.

The verified local development artifacts (temporary, not an installation)
can be launched from this checkout with:

```powershell
$py = 'C:\Users\giaco\AppData\Local\hermes\tools\python-3.14.9+20261021-win32-x64\python.exe'
$tmp = "$env:LOCALAPPDATA\Temp\opencode"
$env:COLI_CUDA = '1'
$env:GQ_EXACT = '1'
$env:DORY_LOOPS = '4'
& $py c/openai_server.py --model "$tmp\dory-serve-link" --engine "$tmp\dory-make-final-run\dory.exe" --host 127.0.0.1 --port 8000
```

Final preservation check: `final-link-verification.json` PASS, all 507
tensors accounted for, original SHA-256 unchanged, zero copied weight bytes.
All temporary acceptance servers and native engine processes have exited.

## Separate tool-calling qualification

`tool-model-acceptance.json` first qualifies the model independently of the
API renderer, using the GGUF's official Jinja template. At four loops with
thinking disabled, it autonomously calls a local `get_inventory` stub,
consumes the returned count 7, calls `multiply` with integer arguments 7 and
6, and reports 42. A separate request with the same tools available chooses
not to call them. Only these two harmless test functions can execute.

The native Dory renderer now includes the checkpoint's own enum/required-aware
tool declarations, assistant call history and grouped tool results.
`template-tools-acceptance.json`: **112 byte-exact template cases PASS**,
including nested declarations, enums, reasoning history and tool-result runs.
OpenAI JSON-string arguments are read as objects before history serialization.
Dory reuses the shared XML parameter decoder/stream filter because its wire
syntax matches; its architecture, equations and prompt renderer remain Dory.

`cuda-tool-api-acceptance.json`: **PASS** through the actual existing HTTP
gateway and the Makefile-built CUDA host, four loops, context 2048:

- Autonomous two-tool task, tool-result continuation and final answer 42.
- Declared function names, exact required arguments and integer types checked
  before the acceptance runner executes its local stubs.
- Non-streaming `finish_reason=tool_calls`; streamed typed argument deltas,
  correct terminal reason and `[DONE]`, without raw XML leaking into content.
- `auto`, `none`, `required` and named-function choices.
- The basic text/SSE, raw completion, stop-string and isolation gates pass
  again in the same server process.

Malformed/incomplete boxes, duplicate arguments, undeclared functions,
missing required arguments, non-finite values and top-level type/enum
mismatches fail closed in the Dory parser. This is not a complete JSON Schema
validator; clients must validate their full schemas before executing tools.
`required` and named choices are prompt-level instructions, **not**
grammar-constrained guarantees. This small deterministic task is not a
general agent benchmark or an assertion of reliability on arbitrary tools.
The autonomous model/API task was tested on CUDA matrix offload; CPU text
serving and CPU/CUDA numerical agreement are separate gates.

Performance limit: the three autonomous HTTP turns took 87.54, 110.93 and
126.42 seconds. The last explains the first harness run's 120-second
timeout. The diagnosed rerun used a bounded 600-second per-request limit,
recorded timings/partial results and verified cleanup on exception. No
runtime hang was observed. Serial prefill, host attention/KV and lack of
prefix reuse make long tool histories slow; this path is correctness-first,
not a fully GPU-resident or performance-qualified implementation.

## CUDA matrix-offload details

`dory ... --cuda TOKEN_ID...` uses Colibri's existing CUDA tensor upload,
packed GGUF decode and matrix primitives. It does not launch another engine.
All matrix projections, FFNs and the output head run on CUDA; embeddings,
normalization, attention and KV management remain on the host in this first
offload path. This is **not** a fully GPU-resident graph.

CUDA selection is explicit. `GQ_EXACT=1` is required so the existing backend
uses FP32 block decoding/activation arithmetic. Failed CUDA initialization
or matvecs are fatal, not CPU fallbacks. CPU-only builds reject `--cuda`.
The Dory error-path suite now includes this rejection (8 Python tests).

`cuda-checkpoint-acceptance.json` records all depths 1-4 and both cache modes,
four tokens each, compared against native CPU and the controlled NVIDIA
FP32 graph. All 8 cases PASS with the same strict limits as CPU:

- Worst logit error vs NVIDIA FP32 graph: 0.000104904175.
- Worst logit error vs native CPU: 0.000184535980.
- Every top token matches both oracles; all logits are finite.
- 289 resident CUDA matrices, 2,992,046,080 tensor bytes at every depth.
- Four-token CUDA matvec counts: 1,156 / 1,796 / 2,436 / 3,076 at depths 1-4.
  The acceptance runner requires these exact counts and nonzero residency.
- `tiny-cuda-acceptance.json`: all 8 synthetic depth/cache cases PASS too.

The host is built natively with MinGW and `COLI_CUDA`, using
`backend_loader.c`. Tests use private copies of the existing v2.2.0 backend
and CUDA 12 runtime from the installed distribution; original files are
never changed. Backend SHA-256:
`e73e6c5aa2d6d5ef6486265b3db6582676b893017937f5e0cd5aaed9f8420cf6`.
The acceptance manifest records DLL hashes and both executable hashes.

A temporary CUDA 13.2.2 compiler/runtime/header toolkit was also assembled
from NVIDIA's individually checksum-verified archives. See
`cuda-toolchain-manifest.json` and `c/tools/dory_cuda_toolchain.py`.
`nvcc --version` reports 13.2.86. No driver or system installation changed.
Rebuilding the shared backend from source stopped at the prerequisite gate:
the Visual Studio installation lacks both `cl.exe` and `vcvars64.bat`
(the C++ tools workload is absent). This is not repeatedly retried or
reported as a successful source build. No CUDA kernel source changed for
this offload implementation; the tested existing backend supplies the
required primitives. `build_dory_cuda.cmd` documents the optional source
build when the C++ workload is available.

The Makefile host path is now verified too: `make -C c dory CUDA_DLL=1`
builds successfully without nvcc/MSVC because it links the existing DLL
loader, not new CUDA kernels. Its image is correctly identified as
`{"cuda"}`, loading `coli_cuda.dll` (not falsely advertising Vulkan).
`make-cuda-checkpoint-acceptance.json` repeats all eight original-checkpoint
depth/cache cases with that Makefile-built executable, comparing CPU,
CUDA and NVIDIA's FP32-controlled graph. All PASS with exact operation
counts, tensor residency and top tokens; worst CUDA/reference logit error
remains 0.000104904175.
