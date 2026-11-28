# EXP-CPU-TOKENIZE-OWNERSHIP-001 — untimed source/allocation attribution

Baseline: `7b75a259f237ac5b1a1e005a540163366586ce79`.
Requirements R1 preservation, R2 attribution, R3 cheap discriminator,
R4 identity/reference, R6 deferred recipients, R9 incomplete closure.
Evidence E119/E120, mechanism M15.

**Untimed attribution passes. No production change, candidate implementation,
performance retry, GPU/model run, noise qualification or gain.**

## Question and method

After the failed reference controls, distinguish transient allocation churn,
retained state and a competing added-token search mechanism without using
invalid latency estimates. Prediction: ordinary-span/BPE scratch is freed by
the end of each encode; repeated fresh-process orders reproduce ownership
counts and complete frozen IDs. Allocation counts alone cannot identify the
dominant CPU cost.

`c/tests/dory_tokenizer_attribution.c` includes the unchanged actual `tok.h`.
Compile-time wrappers observe explicit malloc/free and memcmp requests only
while `tok_encode` runs. They track function/line, requested sizes, peak live
requested bytes, frees and comparison request lengths. They do not replace
tokenizer dispatch, BPE, allocation storage or matching decisions.
No timer is compiled in. No cache/workspace candidate is implemented.

Vocabulary load, caller output, file IO and teardown are outside observation.
Active calloc/realloc, unowned frees, live allocations crossing encode
boundaries and bounded-tracker overflows fail closed. Source scope permits
64 callsites/64 simultaneously live tracked pointers, 100000 allocations,
1MiB/single request and 100million comparisons/site/encode.
The wrappers themselves affect code generation; these are logical
source-call/request counts in the observer, **not** a machine-instruction
profile of the uninstrumented engine, OS allocation counts or allocator time.

`c/tools/dory_tokenizer_attribution.py` verifies the existing 48-file identity
and frozen preparation, builds with the same qualified compiler/flags and
reuses nonce-fenced bounded CPU Jobs. One forward and one reverse fresh native
process encode all six existing inputs once each. This is new instrumentation,
not an assurance rerun or the failed timing design. No QPC worker execution.
All 12 complete ID vectors match the original independent HF-qualified vectors.
Counts, per-site traces and guards match exactly across process/order.

## Actual dispatch and counts

Actual serving tokenizer: `c807fb1d…`, 1000 added tokens, 269443 merges.
Native flags: `o200k=1,tekken=2,ndig1=1,rankbpe=0`; GPT2/DeepSeek/Kimi/NFC off.
Thus this is **not** the generic cl100k branch or rank-only BPE.
All 1000 added contents are unique; 993 begin with byte60 (`<`), seven with
byte91 (`[`). This asset fact is conditional, not architecture-general.

| Frozen case | IDs | malloc/free pairs | Cumulative requested bytes | Peak live scratch bytes | Added-token memcmp calls | hm_get memcmp calls |
|---|---:|---:|---:|---:|---:|---:|
| short |22|27|714|311|59949|45|
| long |1047|1053|51667|40275|5042949|1099|
| unicode |38|50|2029|973|96949|186|
| special |25|28|625|211|53922|44|
| empty (raw edge) |0|0|0|0|0|0|
| boundary |35|42|736|315|56949|59|

Every encode ends with zero tracked live bytes and balanced owned frees.
The outer `Tok` struct is byte-identical before/after; this is a shallow
structure check, not a dynamic deep-immutability proof of every backing byte.
Frozen input files and sources are rehashed after observation.

Screening decomposition:

| Scratch owner/site in unchanged tok.h | short calls / bytes | long calls / bytes | Lifetime |
|---|---:|---:|---|
| pretok_chunk_o200k: cp/off |10 /492|10 /40356|ordinary span, encloses sequential BPE pieces|
| bpe_piece: byte-level s |14 /122|1037 /11111|one piece; whole-vocab hit frees early|
| bpe_piece: soff/slen |2 /80|4 /160|only fallback pieces|
| bpe_piece: kbuf |1 /20|2 /40|fallback merge lookup scratch|

Long has 1037 pieces but only two whole-piece lookup misses (six extra
fallback allocations). Short has 14 pieces and one fallback.
The longest live long-span cp/off pair requests 40156bytes together; its
nested BPE scratch produces the 40275byte observed peak.
These figures are requested host payload, not RSS, heap capacity, physical
traffic, retained-cache size or VRAM. The 64933284 bytes summed from long
added-token memcmp length arguments are **not bytes actually examined**:
memcmp can reject at the first byte.

## Ownership and source attribution

- `tok_load`: JSON root owns borrowed vocabulary/added-token strings.
  `vocab` hash keys borrow those strings; merge keys are individually owned.
  `tok_free` frees merge keys, both tables, metadata arrays, then JSON root.
  Encode uses `hm_get`, not `hm_put`; no source-observed scratch escape.
- `tok_encode`: scans ordered added tokens at each eligible raw-byte position
  (`nsp=1000`), preserving longest-first match semantics. It repeats on every
  input, irrespective of prefix reuse or exact-repeat eligibility.
  The memcmp counter excludes length-rejected candidates and unexecuted
  short-circuit branches; it is not all inner-loop iterations.
- `pretok_chunk_o200k`: allocates cp/off per nonempty ordinary span and frees
  both after its BPE calls. No overlap between successive span allocations.
- `bpe_piece`: s is temporary; whole-vocab hits bypass fallback arrays.
  Fallback owns soff/slen/kbuf, frees all before return. No persistent BPE
  memoization is observed.
- `dory_serve.h`: command owns payload; caller allocates IDs at
  `(payload_bytes+64)*sizeof(int)` before encode, retains IDs through prefix
  matching/prefill/prefix-save, then frees before decode. Those output payloads
  are 756/20688bytes for short/long, excluded from the internal-scratch table.
  Prefix reuse does not bypass encode. Per-output-token decode allocation is
  a different lifecycle/metric and is not measured here.

An eventual workspace must be caller/worker-owned or explicitly synchronized;
putting mutable scratch in a shared tokenizer would add a concurrency hazard.
Retaining high-water storage can increase idle host memory; zero surviving
temporary bytes today does not imply a free memory saving from pooling.

## CPU verification and retained identities

From `c/`:

```
python -m pytest tests/test_dory_tokenizer_attribution.py tests/test_dory_tokenizer_baseline.py tests/test_dory_serving_boundary.py -q
24 passed, 83 subtests passed in 0.99s
```

Tests cover default denial before reads, complete IDs (not count alone),
wrong dispatch/order/guards/counts/sites/sizes, actual retained-vector/count
replay and four native ownership-failure self-tests. Those four self-tests
exit before tokenizer loading/encoding. The observation ran two tokenizer
processes/12 encodes plus one positive ownership self-test; qualification
adds four negative self-test starts, not timing samples.
An initial unit-only run skipped the not-yet-created private observation;
the final command has no skips. No attribution execution failed or retried.

Private root: `Temp/opencode/dory-tokenizer-attribution-v1`.
Raw receipt SHA `5c3e919d7d7d0b86276e7ada78812c54292256ec0d4c1ee7f78c3a519922f224`.
Observer image SHA `caa438efe2beddc22c567d1d366c1559b107abc6e4c1ef0a5c37327db00f8f75`.
Public result binds source, executable, full stdout and retained receipt.
Inherited Jobs require zero active descendants, empty stderr and released
logs. Production sources, frozen inputs and the failed CPU campaign are unchanged.

## Feasibility-first re-ranking, not a performance ranking

| Priority | Hypothesis / next discriminator | Decision and uncertainty |
|---|---|---|
| Deployment incumbent | NO_CHANGE | Only qualified choice; retain |
| 1, cheap non-timing G0 | H-ADDED-BYTE-FILTER: ordered matching can reject candidates whose first byte differs, without changing selected span/ID | 1000 entries start at only two byte values; multi-million observed calls justify a small semantic/adverse-case model, not a speedup claim. Preserve existing relative order, longest match, raw UTF8, added non-special tokens and ordinary-span boundaries. No production index/filter yet |
| 2, conditional ownership feasibility | H-ENCODE-WORKSPACE: caller-owned reusable cp/off/BPE scratch | Actual churn exists but peak is only40275bytes on long, and most pieces take whole-vocab fast path. Allocator fraction unknown. Do not implement before a distinct useful-cost case; concurrency/high-water/failure safety are gates |
| Down-rank | Full rendered-prompt memoization | Real repeat eligibility unknown, invalid long timing cannot justify it; changes retention/eviction/ownership. No cache patch |
| Deferred | All tokenizer candidate timing; failed CPU reference design; NR4/QNS/strict-serving physical scope | Existing failures remain hard gates. New non-timing data is not control qualification. No warmup-only retry or cross-scope reuse |
| Startup backlog | Immutable scale-upload batching | Still zero direct warm-path wait removal; no re-run needed |

The first-byte implication is an exact necessary condition for nonempty byte
equality, but preserving a full matcher requires independent adverse-case
tests: overlapping lengths, equal-length priorities, partial tail matches,
empty entries, UTF8, literal/control markers, output capacities and exact
ordinary-span boundaries. Next minimum work is that **untimed applicability
model/test plan only**, not an engine patch or timing campaign.

Allocation count versus comparison count is not a time ratio. No Amdahl
fraction or gain interval is available. This evidence cannot explain the
7.498% reference excursion; CPU scheduling/frequency/allocator causes remain
unidentified. Full-model/default gains, real latency/VRAM improvement, matched
ceilings, convergence and transfer savings remain unestablished.
Transfer the ownership/site-observer method conditionally; recipient dispatch,
NFC, added-token order and concurrency require mapping. Recipient runs deferred.
