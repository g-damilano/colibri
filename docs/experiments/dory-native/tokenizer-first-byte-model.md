# EXP-CPU-TOKENIZE-FIRSTBYTE-G0-001 — ordered matching applicability

Baseline: `38257a6a7c30ed192f791ebb449bf592fdb5a5fc`.
Requirements R1 preservation, R2 attribution, R3 minimum discriminator,
R4 identity/reference, R6 deferred recipients, R9 incomplete closure.
Evidence E121/E122; M15, H-ADDED-BYTE-FILTER.

**Untimed G0 model passes. No native filter/index candidate, production
change, reference-control retry, timing, model inference or GPU run.**

## Hypothesis, prediction and boundary

H-ADDED-BYTE-FILTER: ignoring nonempty added-token candidates whose first
byte differs cannot change the first matching entry in an authoritative
ordered table. Preserve the original index within each first-byte bucket;
do not re-sort or deduplicate entries, change raw-byte offsets, normalize
text or distinguish control from non-special added tokens.

For each raw-byte position, full equality implies first-byte equality.
Filtering removes only impossible matches, retaining the order of every
possible match. Thus the earliest hit position and first matching table
index agree. By induction the next cursor, all added hits and ordinary
span boundaries agree. With unchanged downstream pretokenization/BPE,
added IDs and capacity emission, equal partitions yield equal output IDs.
This reasoning assumes the same effective byte strings/lengths and order;
it is not permission to reinterpret arbitrary tokenizer metadata.

Actual Dory's table is longest-first, so its longest-match semantics follow.
The generic model also deliberately preserves an unsorted caller's order;
silently sorting that input would change semantics.

## New untimed experiment

`c/tools/dory_tokenizer_match_model.py::scan` implements two **Python models**:
source-shaped exhaustive scanning and ordered first-byte buckets. It returns
complete partitions plus logical candidate-visit/comparison counts, not time.
Bucket construction is performed by the model, not costed as a native index.

`c/tests/dory_tokenizer_match_model.c` includes unchanged `tok.h`:

1. Export all 1000 entries in the **actual native qsort order**, with IDs and
   effective content bytes. Verify completeness against the hash-bound JSON
   and nonincreasing lengths. No reliance on Python sort stability.
2. The Python filtered model emits an explicit binary span schedule per
   frozen input. The native helper does **not** contain a filtered scanner.
3. Observe successful `tok_encode` comparisons and their native table indices,
   raw offsets, lengths and eligible-comparison counts. All six native traces
   must equal the model's exact hits/partitions; counts independently match
   preceding attribution.
4. Separately replay scheduled ordinary spans through the unchanged actual
   `pretok_chunk_o200k`, interleaving scheduled added IDs. Compare complete
   outputs with the reference and retained independent-HF-qualified vectors
   at zero/truncated/exact/full capacities. Check every unused output tail
   and head guard, not just a final count/hash.

The bridge validates schedule framing, contiguous coverage, added-entry
identity and capacities. Shared downstream BPE is intentional composition
scope, not a second independent BPE implementation. The frozen full-ID vectors
already carry independent HF evidence. No model weights are loaded.

The original 48-file release identity, qualified tokenizer `c807fb1d…`,
raw preparation `e5775e2b…`, native source/build flags and compiler are reused
unchanged. New bounded Jobs compile and run one export process and one
verification process: 22 reference encodes and 22 span replays, with 6 full
hit traces/22 capacity pairs. This is new instrumentation/semantic
discrimination, not a repeated performance sample. CPU Job limits remain
60s build/15s export/30s bridge; no unowned process is stopped.

## Results — operation counts only

| Frozen input | Native/reference eligible comparisons | Filtered model eligible comparisons | Reference table visits | Filtered table visits | Exact hit/span/ID agreement |
|---|---:|---:|---:|---:|---|
| short |59949|5924|60948|6913|pass|
| long |5042949|5924|5043948|6913|pass|
| unicode |96949|5924|97948|6913|pass|
| special |53922|9877|54921|10866|pass|
| empty raw edge |0|0|0|0|pass|
| boundary |56949|5924|57948|6913|pass|

All table visits include length-rejected candidates; eligible comparisons
count only positive lengths that fit the remaining raw input. These are
logical source/model operations, not baseline machine instructions,
memcmp bytes examined, allocation costs or a speedup ratio.
Seven native added hits each in short/long/unicode/boundary, eleven in the
literal-special case, zero in raw-empty. All frozen capacity vectors match.

The long ordinary text has no additional marker-start work in this model,
so its filtered eligible count equals short's. This is an asset/input fact,
not a general context-length ceiling: text containing many `<`/`[` or
recipient tables with broad first-byte alphabets can retain much more work.
All 1000 Dory entries start with just those two bytes; there is no assumption
that other tokenizers do. A future native index would have initialization,
storage, lookup, teardown and error-path costs not estimated here.

## Adversarial tests and verification

From `c/`:

```
python -m pytest tests/test_dory_tokenizer_match_model.py tests/test_dory_tokenizer_baseline.py tests/test_dory_serving_boundary.py -q
27 passed, 86 subtests passed in 0.93s
```

The new model tests compare both models with an independent
all-occurrences/earliest-position/table-priority oracle:

- 381 exhaustive input/table combinations (binary alphabet, lengths 0–6,
  three tables), 128 deterministic seeded cases, and explicit adverse cases.
- Empty entries ignored, unknown bytes, overlapping prefixes, adjacent hits,
  earliest-position priority, longest-first selection, duplicates with
  differing IDs, equal-length order, deliberately unsorted input tables,
  partial tails, multibyte UTF8, raw NUL/invalid bytes, literal and control
  marker representations. Raw-byte model cases do not qualify serving
  acceptance of NUL/invalid UTF8 or JSON metadata containing NUL.
- Counterexample: first-byte equality is not sufficient for a match;
  full content comparison is still required.
- Exact serialized span schedule, missing/duplicate native records, wrong
  ordinal/capacity, changed hit/index/count, reordered/truncated complete IDs,
  guard/projection failure and default denial before any input read.

Native complete-ID/capacity execution covers the six actual frozen inputs;
synthetic adverse tables are model/oracle tests, **not** expanded native
tokenizer metadata qualification. The retained-output test replays actual
native rows and all six binary plans without new native runs.
The initial unit-only check skipped that not-yet-created receipt; the final
command has no skips. No model/bridge execution failed or was retried.

Private root: `Temp/opencode/dory-tokenizer-match-model-v1`.
Raw receipt SHA:
`8b4bd72109448748f64a649dd1aeec8c6c460f70a76d2b4d07e910d517c57058`.
Bridge image SHA:
`ff3f43b67127e57c9ed8d72999388692f8072c7da638641d350bdd495411d20a`.
Source/image/log/plan bindings are retained; all preexisting frozen identities
remain unchanged. Empty stderr, zero active owned Job descendants and file
release are mandatory in the reused wrapper.

## Decision, ranking, transfer and next step

G0 supports **conditional applicability**, not native G1, G2 or integration.
NO_CHANGE remains the deployment incumbent. Among information tasks:

1. H-ADDED-BYTE-FILTER advances to a separately scoped, isolated native
   correctness-only G1 proposal. Preserve original table index priority,
   raw spans, complete IDs, all capacity/error behavior, immutable table
   ownership and lifetime. Choose a minimal selector only after declaring
   its build/storage/error-path contract. No engine/default patch yet.
2. Caller-owned encoding workspace remains conditional second; its timing
   fraction is unknown. Full-prompt memoization remains lower priority:
   actual repeat eligibility and useful removable latency are unresolved.
3. CPU timing and NR4 remain deferred. This G0 result does not repair the
   failed 7.498% CPU controls, identify its cause or authorize candidate
   timing. No warmup search, threshold relaxation or assurance rerun.

Any subsequent candidate needs focused native G1 before G2 and independently
valid new measurement controls before performance interpretation. Existing
negative timing evidence cannot be replaced by operation-count ratios.
No Amdahl fraction, gain interval or actual host-memory/VRAM improvement is
established. Full-model/default gains, real-workload latency/VRAM, matched
ceilings, convergence and transfer savings remain unproven.

Transfer the ordered necessary-predicate proof and adversarial plan, not
Dory's two-byte alphabet or counts. Recipients must map effective string
lengths, ordering, normalization timing, dispatch, mutable/shared state and
failure cleanup. Recipient campaigns remain deferred; no upstream PR.
