# EXP-CPU-TOKENIZE-SELECTOR-G1-001 — isolated native correctness

Baseline: `102728b49b6e537d61ccfb19398d0fb2cd1c9c04`.
Requirements R1 preservation, R2 attribution, R3 focused discriminator,
R4 identity/reference, R6 deferred recipients, R9 incomplete closure.
Evidence E123/E124/E125; M15, H-ADDED-BYTE-FILTER.

**Focused isolated G1 passes. Native candidate exists only in standalone test
code. No production/default integration, timing, reference-control retry,
GPU/model run or qualified performance gain. NO_CHANGE remains installed.**

## Declared contract and minimal implementation

Before implementation/execution, declared `tokenizer-selector-g1-contract.json`,
SHA `14c2ab4d…`. It remains unchanged and is bound into the private receipt.
Its storage/ownership/order/failure contract is implemented in
`c/tests/dory_added_selector.h`:

- One checked allocation of `(257+nsp)*sizeof(int)`: 257 prefix offsets and
  space for authoritative original indices. Actual Dory requests 5028bytes.
  Initialization uses a 256-int stack cursor. No selector allocation during
  encoding. This is extra host storage, not a memory/VRAM saving.
- Iterate the existing table in order when building first-byte buckets.
  No sorting, deduplication, normalization or special/non-special distinction.
  Ignore empty entries, as the reference does. Use full byte equality after
  the byte selector and preserve earliest raw position before entry priority.
- The caller owns the index; it borrows `Tok`, `Special` and string storage.
  Successful initialization freezes the index. Encode accepts a const index;
  no request pointers are retained. Caller must retire all encodes and dispose
  the index before tokenizer mutation/destruction. No locks or concurrent
  mutation support are supplied or qualified.
- Initialization validates counts, effective lengths, pointers and IDs before
  allocation. Injected allocation failure leaves an empty object and unchanged
  borrowed tokenizer; initializing a live index rejects without mutation.
  Invalid owner/input/capacity rejects before output writes. Disposing empty
  or already-disposed objects is safe and never frees borrowed metadata.
- The isolated encode copy changes only added-token discovery; ordinary
  chunks call unchanged actual pretokenization/BPE and added IDs/capacity
  emission follow the strict reference. No output memoization or BPE change.
  TOK_NFC builds are explicitly excluded. The actual normalizer is null.

The original `c/tok.h`, renderer, serving/runtime and installed engine are
unchanged. No production source includes or dispatches this header. Removing
the standalone files is not needed for rollback: the installed path never
selected them.

The owner pointer/count checks are guards, not an immutable-file lock or deep
runtime fingerprint. In-place metadata mutation or freeing an owner during an
encode violates the declared caller lifetime contract. Index-byte snapshots
and shallow `Tok` snapshots validate the tested cases, not every reachable
backing byte or all concurrent use.
Existing downstream BPE allocation failure behavior is unchanged and not
newly fault-injection-qualified by this candidate.

## Focused discriminator and strict reference

Prediction: the native selector preserves every hit index/raw span, complete
ID, capacity prefix and guard against **unchanged** `tok_encode`; initialization,
encoding and failure cleanup respect the declared ownership contract.

`c/tests/dory_tokenizer_selector_g1.c` observes successful comparisons in the
original scanner without editing it. It compares original/selector hit
offsets, lengths and native table indices. Equal hits imply identical ordinary
span boundaries, including no-hit and adjacent-hit cases.

One suite covers:

- Six frozen real inputs and the same qualified serving tokenizer/build.
  Frozen complete vectors retain independent HF evidence; actual native
  metadata/order is reused from the preceding G0 export, not Python-sorted.
- Twelve explicit adverse tables/texts: overlapping lengths, deliberately
  unsorted order, duplicate content with differing IDs, earliest position,
  ignored empties, empty table/input, adjacent markers, partial tail, UTF8,
  raw NUL/invalid bytes, literal/control representations, same-first-byte
  nonmatches.
- 64 deterministic seeded native fixtures with overlapping/empty entries
  and varied table order.

Synthetic fixtures temporarily replace only the loaded tokenizer's `Special`
view in the standalone harness, preserving the actual BPE tables. Restore the
original view before `tok_free`. These are effective raw-byte table tests, not
qualification of arbitrary JSON metadata, serving NUL acceptance or recipients.

For every case, compare all reference/selector IDs at zero, truncated, exact
and slack capacity (deduplicated). Check head and **all unused output words**,
including unused capacity and the backing tail. The index bytes must remain
unchanged after every encode and no extra index allocation may occur.
Dispose the index twice and require exactly one owned free.

An independent Python per-entry `bytes.find` oracle selects earliest position
then authoritative entry index. It agrees with native traces and the earlier
filtered model for all 82 cases. It does not implement downstream BPE:
synthetic complete IDs are checked against the strict native tokenizer;
real complete IDs additionally match the frozen independent vectors.

## Results and verification

```
cases 82
capacity_pairs 314
frozen_complete_ID_capacity_pairs 22
index_bytes_actual_Dory 5028
timing_runs 0
GPU_runs 0
```

314 reference and 314 selector suite encodes; one suite process, plus one
ownership/failure self-test process with additional API calls (not timing
samples). Self-tests inject initialization allocation failure and check
live-object rejection, invalid metadata before allocation, wrong owner,
changed owner metadata, negative length/capacity, null-buffer rules, empty
encode, idempotent disposal and zero live indices.

From `c/`:

```
python -m pytest tests/test_dory_tokenizer_selector_g1.py tests/test_dory_tokenizer_match_model.py tests/test_dory_tokenizer_baseline.py tests/test_dory_serving_boundary.py -q
32 passed, 97 subtests passed in 1.07s
```

Includes receipt/suite replay without new native execution, contract/ID/span/
capacity/guard/storage/cleanup record rejections, default denial before input
reads and inherited G0/serving-boundary regressions.
The initial unit-only run skipped the not-yet-created receipt; the final
command has no skips. No native G1 execution failed or was retried.
The deliberately injected allocation failure is a contract self-test,
not a performance failure or rebaseline.

`c/tools/dory_tokenizer_selector_g1.py` verifies the frozen 48-file seal, raw G0
receipt and prior artifacts; binds new sources/contract, compiled image, suite
and logs; and uses bounded nonce-fenced CPU Jobs. Budgets: 60s build, 10s
self-test, 30s suite; maximum 100 cases, 8192 input bytes/case and 4096
synthetic entries/case. Empty stderr, zero owned active descendants and file
release are required. No unowned process is terminated.

Private root: `Temp/opencode/dory-tokenizer-selector-g1-v1`.
Raw receipt SHA:
`a07654b446f432084486c5e1d127402fa4115c4626289fa079acc1cceb187f75`.
Native image SHA:
`923dc03075c169c8ae52eef87c681985901894e27d8145e1a6ec05e43f26172e`.
All retained source/image/log/suite bindings replay; the original failed CPU
timing receipt remains byte-identical. No QPC worker or GPU was released.

## Decision, uncertainty and queue

G1 correctness prediction holds within this focus. It does not establish
speedup, startup/build overhead, hardware limits, real TTFT or API gain.
The 5028byte index is an additional host payload and is not an RSS estimate.
The prior G0 operation-count reduction is not a speedup ratio or Amdahl input.
No real prompt-repeat eligibility assumption is needed for this selector;
that removes one dependency of full-prompt memoization, not its timing gate.

NO_CHANGE stays the only qualified deployment choice. The isolated selector
remains first among candidate information tasks; workspace is conditional
second and full-prompt memoization lower. Before any G2 release, separately
design and CPU-qualify a distinct, decision-relevant independent measurement
control plan. Do not reuse/retry the failed 7.498% CPU design, search warmups
or relax thresholds. No automatic measurement campaign is queued here.

Broader numerical/metadata/workload tests, immutable ownership under actual
integration, API/default full regression and actual G3–G5 remain undone.
Do not integrate this test header or promote based on focused parity.
The cause of the previous noise remains unidentified.

Transfer requires mapping authoritative effective strings/order, tokenizer
dispatch, NFC timing, ownership, failure cleanup and concurrency. Reuse the
stable-index contract and adverse plan, not Dory-only storage/count or gain
claims. Recipient campaigns and upstream PR remain deferred.
Full-model/default gains, real-workload latency/VRAM, matched ceilings,
convergence and measured transfer savings remain unestablished.
