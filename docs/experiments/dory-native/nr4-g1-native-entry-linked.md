# EXP-NR4-FLOAT-CODES-NATIVE-LINK-PREP-001

## Native request entry

`c/tests/dory_nr4_request.h` defines the shared CPU-only request parser and
shape validator. The worker main accepts precisely:

```text
--case fmt I O S rowWords sharedCap device weights.u32 activations.f32 output.f32
```

All seven numeric fields use overflow-checked decimal parsing; whitespace,
signs, hex, exponent/fraction syntax, missing/extra fields and overflow fail.
Formats113/114, block-aligned bounded dimensions, exact padded row stride,
nonempty distinct output/input path strings and device/cap ranges are checked.
The parser does not open files or query CUDA and does not partially update
the request on failure. It is not an OS-level path-alias/security validator;
the parent still owns and resolves all paths and binds their contents.

Malformed requests return2. Valid requests **still unconditionally return
GPU HOLD/3**, without calling the prepared device routine.
There is no environment/nonce/JSON bypass. Both Python GPU admission and
the process adapter's native fence remain unchanged.

`nr4-g1-native-entry-tests.json` records **38 tests/57 subtests**.
The actual parser header is copied byte-for-byte into a standalone MSVC
CPU-only harness (no CUDA includes/libraries) and passes92 checks across
valid requests, zero-cap dispatch rejection, bad shapes/strides, malformed/
overflow/null fields, path-string collision and failure-state preservation.
No CUDA-linked executable is used for these tests.

## Offline linking and final-code gate

Native builds use the checksum-matched isolated header/candidate source,
not main's unchanged CUDA header and not a historical DLL/import library.
The worker TU includes that isolated backend; it is not linked twice.
Companion TUs use the same macro0/1 definition and strict SM120 compiler
options as the matched reference/candidate builds.

The normal backend companion set is retained for conservative build parity.
Independent source review identified `cuda_chain.cu` as the minimum required
companion, but reducing build scope would not discriminate this numerical/
identity hypothesis and is deferred.

Reference/candidate EXEs are offline artifacts only. Do not launch them even
for `--help`: CUDA fatbin registration/runtime loading is outside the CPU-only
test scope. A PE header, export table, embedded macro or successful link alone
does not establish final kernel identity.

The final check is fresh read-only extraction by checksum-qualified tools,
all four packed NR1/NR4 Q5/Q6 symbols, every emitted TU copy, SM120 target,
exact instruction encodings and register/stack/shared/local resources versus
the prior compile discriminator. Each image/tool is bound before/after;
fresh re-extraction separately checks saved-receipt integrity/provenance.
These checks never execute the image or grant GPU admission.

## Verified results

- `nr4-g1-linked-build.json`: both offline links exit0, empty stderr.
  CPU build wall costs176.42/174.91s are not inference measurements.
- Reference executable SHA-256:
  `9207f21be7c2aaab74df56675d4637e05a54b9488e392d799097f4eaa9061d40`.
- Candidate executable SHA-256:
  `ef3f255b7109f7707ac6ddc6c3cfec0a226ed783962dc5573744b59483a8cc23`.
- `nr4-g1-linked-identity.json`: both actual AMD64 PE executables pass
  independent final-code extraction and fresh re-extraction. All four
  expected kernels, **two TU copies each**, match the compile-G0 encodings
  and complete resource tuples. NR1 is identical between modes.
  NR4 raw registers remain76→78(Q5)/79→80(Q6), in allocated80 bins;
  no new stack/local resource footprint is introduced.
- Eight contained read-only cuobjdump processes complete with verified
  cleanup. Identical initial/fresh receipt hashes reflect repeatable new
  extraction, not reuse of a saved dump as independent provenance.
- `nr4-g1-linked-cli.json`: the actual linked artifact/source/corpus
  identity manifest passes the runner's file-only check for128 cases.
  Default execution is rejected with GPU HOLD. Only Python and read-only
  disassembler processes ran, **not either worker executable**.

Private artifact root:`Temp/opencode/dory-nr4-worker-linked-v1`.
The private identity file binds final images, extraction receipts, source,
isolated header/backend/companions and build receipt. No artifact was
installed. Source review confirms argument order and unchanged HOLD fence;
path-alias validation remains a future admission concern.

**Final linked-kernel identity gate passes offline.** This does not qualify
device correctness or make the campaign runnable: executable main and parent
admission deliberately remain HOLD.

## Remaining frontier

Even linked-code identity is only offline applicability evidence. No device
output, full-model parity, throughput, TTFT/HTTP latency, hardware ceiling,
recipient result or transfer-cost saving is inferred. NO_CHANGE remains
installed. Device G1 requires reviewed provider/process wiring and an
owner-authorized exclusive idle interval with qualified physical coverage.
The prepared native routine must not be exposed through a loader to bypass
the unconditional executable/parent HOLD.
