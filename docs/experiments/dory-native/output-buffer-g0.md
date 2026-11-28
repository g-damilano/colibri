# EXP-OUTPUT-BUFFER-G0-001 — bound feasible; useful cost unknown

Baseline `4badc4f12566b9087973fd52a554085c961a34b6`; E142/M17.
Requirements R1 preservation, R3 bounded evidence reuse, R4 artifact identity,
R6 deferred recipients, R9 incomplete closure.

**CPU G0 passes: unchanged single-token decoder admits a vocabulary-derived
151-byte reusable output buffer on this snapshot. No production candidate
or performance gain. NO_CHANGE remains installed.**

## Distinct uncertainty and selection

Previous CPU work concerned input encoding/matching; E141 concerned resident
GPU attention scratch. Neither answers the output-path buffer question.
`dory_serve.h` presently allocates/frees a byte buffer for every emitted
non-EOS token, between sampling and DATA. Hypothesis: reuse could remove that
particular allocation pair without changing bytes, precision, sampling,
cache semantics, capabilities or protocol framing.

Prediction: every loaded token's decoded payload fits its encoded source
string length plus one; the maximum over the complete loaded table bounds
all one-token outputs. Added tokens override vocab IDs and decode literally;
ordinary tokens use the ByteLevel inverse, not UTF-8 output normalization.
The writer must consume explicit-length bytes before storage can be reused.

This is a cheap feasibility discriminator, not evidence that allocation
dominates serving. Against NO_CHANGE, implementation remains deferred until
a distinct useful-cost case exists. It does not justify another noisy timing
campaign. Closed tokenizer/NR4 controls, prefix reclamation and static
attention-score shrinking are excluded, not revived.

## Method and identity

`c/tests/dory_output_buffer_g0.c` includes unchanged `tok.h`; no weights,
GPU library, engine, server, inference or sampler is loaded. Exactly one
bounded compiler job and one untimed decoder worker ran through the existing
nonce-fenced private CPU Job controller. No process outside those jobs was
contacted or interrupted.

Qualified compiler SHA:
`7e7ed95e0333c76afa593cbb732a4f22c37a9420b091a66b0ebb27077bf3a9b4`.
Serving tokenizer SHA:
`c807fb1d03eaf95ff61f8bdfe9bb62372394fdc0e24448addf2345af29bae141`.
Twelve input bindings cover the observer, tests, decoder and its JSON/Unicode
headers, serving/writer source, compiler and tokenizer. Bindings are rehashed
after execution. This is a new isolated observer, not binary equivalence to
the installed engine or replacement of the strict reference.

For all IDs0..131071, decode once into a fresh source-length-plus-one buffer
and once into a stateful reused maximum-size buffer. Compare complete returned
length and bytes including terminator; verify16-byte tail canaries. Reused
payload is not cleared between IDs. Check invalid IDs -1/131072 decode empty.
Export each source capacity, returned length and complete payload.

The Python checker independently builds the final ID table with added-token
overrides, C-string NUL truncation, literal added-token output and a ByteLevel
inverse. It compares every exported byte, checks exact record coverage and
rejects corrupt lengths/capacities, truncation and trailing data.

Current source ordering is checked:

`sample -> EOS/end exclusion -> source strlen -> malloc -> decode -> DATA -> free -> write-failure handling`.

`coli_serve_write_data` uses explicit-length `fwrite` and synchronous `fflush`
before return. This is storage-use evidence at the stdio API boundary, not
network-delivery timing or end-to-end streaming qualification. Error handling,
cancellation, allocation failure and actual protocol integration are not
qualified by this harness.

## Observation

| Item | Result |
|---|---:|
|Complete token IDs compared|131072|
|Decoded bytes compared|891134|
|Maximum source capacity including terminator|151 bytes|
|Zero-length outputs on this vocabulary|0|
|IDs with embedded NUL output|1|
|Reference/reused length, payload, terminator and guards|all equal/intact|
|New GPU/timing/serving runs|0|

Complete ID/length/payload digest:
`d206a357157d618c396b16adc37f2ff70fb40d6226415c30c7734d674bcfc901`.
Native output digest:
`fd47ee004f17f0a1814d4b002b51a70d2756e7f52f02ff7c07f106b267e227ae`.
Observer binary SHA:
`e5bbfe42cb5878ac1a41e095662227286f7c7381352b106d4c1d116f71c6e9c3`.
Private receipt `Temp/opencode/dory-output-buffer-g0-v1/g0.private.json`,
SHA `40ff948ffe5b40bb9011e622618ebb5a233da6a43a202ab351885a2bfd98b5d5`.
Raw output, build/worker requests and logs remain private beside the receipt.

151 bytes is a bound for this exact loaded vocabulary, not an
architecture-general constant. No generated-token frequency or allocation
latency is measured. Native enumeration includes EOS IDs for stronger buffer
coverage; actual serving excludes them before decoding.

## Tests, failed fixture and decision

Initial CPU fixture run: **1 failed,5 passed,11 subtests passed**. The fixture
incorrectly expected9 bytes for `ĠaĊĀ`; its UTF-8 source is7 bytes, hence8
with terminator. Corrected only that expectation before the native build.
This failure is retained here; no runtime algorithm or gate was relaxed.
After correction:

```
python -m pytest tests/test_dory_output_buffer_g0.py -q
6 passed, 11 subtests passed in 0.15s
```

Combined regression from `c/`:

```
python -m pytest tests/test_dory_output_buffer_g0.py tests/test_dory_attention_scratch_g0.py tests/test_dory_prefix_lifecycle_evidence.py tests/test_dory_prefix_retirement_contract.py tests/test_dory_prefix_retention_g0.py tests/test_dory_lifecycle_g0.py -q
37 passed, 69 subtests passed in 0.76s
```

Tests cover all256 inverse bytes, literal Unicode added tokens, empty/missing
IDs, embedded NULs, loaded-table overrides, malformed IDs, exact bounds,
corrupt payload/header/length and incomplete/trailing native coverage.

A subsequent read-only replay command initially omitted `encoding="utf-8"`
when opening the tokenizer and failed under Windows' default CP1252. Reissued
with explicit UTF-8, it revalidated all12input hashes, binary/raw identities
and all131072payloads. No compiler/decoder worker was rerun. Both old failed
CPU timing receipts and the consumed diagnostic claim rehash unchanged.

Decision: **G0 bound feasible; defer production implementation and G1 selection
because useful cost is unestablished.** A future candidate must derive its
bound per tokenizer, own storage per serving worker/request (not mutable shared
Tok), preserve explicit lengths/empty DATA/EOS/cancellation/write errors and
allocation-failure cleanup, and pass focused protocol tests before any
performance screen. Startup scan, retained memory and allocator effects must
be counted. Removing one allocation pair is not a speedup claim and does not
remove decode, serialization, flush or GPU work.

Transfer M17 conditionally to recipients using the same single-token decoder
and synchronous length writer only. Different vocabularies, multi-token
decoding, NFC engines, async writers and parallel ownership require separate
proofs; do not transplant151 or infer saved search hours. Recipient campaigns
remain deferred. No default changes, G2–G5 acceptance, new real-workload
latency/VRAM gains, matched ceilings, convergence or measured transfer savings.
