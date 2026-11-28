# EXP-ATTENTION-SCRATCH-G0-001 — reject static shrink; NO_CHANGE

Baseline: `acf660e67e7177e98c3a15383b319b6d84a85bda`. Evidence E141,
requirements R1 preservation, R3 bounded evidence reuse, R4 identity,
R6 deferred recipients, R9 incomplete closure.

## Re-ranking after lifecycle deferral

These are qualitative engineering decisions, not measured expected gains,
probabilities, development savings or performance ceilings.

| Frontier | Decision against NO_CHANGE |
|---|---|
| NO_CHANGE | Deployment winner; no candidate performance acceptance |
| Static resident attention score footprint | Selected bounded CPU discriminator: determine whether allocation is unused or can shrink without changing contracts. No GPU needed |
| New serving-boundary observability | Remains conditional/deferred: wall controls failed; provider/runtime lease and physical interval coverage unresolved. No repeat timing design or instrumentation campaign selected |
| Packed liveness / Q6 aligned reuse | Generated-load improvement unproved; operation counts cannot establish speed. No new implementation or timing selected |
| Prefix reclamation | Excluded: E139/E140 establish neither persistent invalid eligibility nor checked release |
| Tokenizer selector | Focused G1 only; failed timing controls remain closed; no integration/timing |
| Grouping, BF16 arithmetic, broad graphs, QNS | Prior exclusions and deferrals unchanged |

## Hypothesis, discriminator and result

Hypothesis: a single resident score buffer might be unnecessary on the bounded
fused route, or permit visible-length storage despite full context.
Prediction required for a minimal static candidate: no live score accesses,
or an independently bounded compact pitch through both dispatches.

`c/tools/dory_attention_scratch_g0.py` binds six source files and the retained
serving metadata (config SHA
`398cd79a09dc9500d3245dc0132e109f10bf90eda0a47e25791337b5b82f1801`).
It checks actual caller geometry, allocation, backend range checks,
non-alias admission, selectors and source score/KV indexing. Eighty modeled
cases span five contexts, global/sliding geometry, short/full positions and
both fused-flag settings. This is source/integer evidence, not executed CUDA.

**Reject minimal static deletion or visible-only allocation shrinking:**

- Exactly one resident score allocation per state: `capacity * heads * 4`.
  It is shared across attention layers, not multiplied by virtual depth.
- Fused attention writes probabilities to caller-visible global scratch.
  Three-stage fallback writes, normalizes and reads that scratch.
- Full-capacity range admission occurs before the fused/parallel selector.
  Even a one-position operation cannot pass with compact visible-only storage.
- Score head pitch and KV pitch/modulo share `CcDoryAttention.cap`; changing
  cap to shrink scores also changes cache addressing. No separate score stride.
- Full-history layers reach the full pitched extent at full context. Sliding
  layers do not justify shrinking the state-wide buffer used by global layers.

Historical `STATUS.md` already records probability-scratch preservation and
explicit scratch tests for bounded fusion. That evidence is reused, not
presented as a newly discovered dead-store opportunity. The new question is
static allocation feasibility and its size at actual geometry.

Actual metadata expands to 192 virtual layers, including 24 global and
72 sliding attention layers; other layers are not attention. Requested
score payload at 16 heads:

| Capacity | Bytes per state |
|---:|---:|
|256|16384|
|1024|65536|
|2048|131072|
|8192|524288|
|262144|16777216|

These are arithmetic requested payloads, not measured physical VRAM, installed
active capacity, allocator savings or performance. The largest row is a
bounded geometry case, not evidence of active serving context. At context2048,
even hypothetical complete removal targets only128KiB per resident state.
Host score allocation is separate and not modified or included in these sizes.

An independent score stride, lazy growth or changed scratch API would be a
different candidate requiring backend/caller/correctness qualification.
No such candidate is implemented or selected on this evidence.

## Verification

From `c/`:

```
python -m pytest tests/test_dory_attention_scratch_g0.py -q
5 passed, 15 subtests passed in 0.15s
```

Tests cover dispatch visible64/65, disabled fusion, shared-memory rejection,
exact-byte admission and one-byte-short refusal, offsets/multihead pitches,
ring wrap and malformed geometry, actual source bindings and retained metadata.
Private receipt:
`Temp/opencode/dory-attention-scratch-g0-v1/g0.private.json`,
SHA `64a8976926a90e1767ad18b34439f687c4b868408b450f702dde005c4032b1bf`.
All seven input hashes are rechecked after writing.

Decision: stop this minimal hypothesis at G0. No production changes, native,
serving, GPU or timing runs; no G1–G5 or new gain claim. Failed timing designs
and consumed claims remain closed. Reopen only on a distinct contract-safe
mechanism with decision-relevant footprint/workload evidence. Transfer M08's
scratch-preservation and coupled-pitch exclusions, not savings; recipient
campaigns remain deferred. Real-workload gains, ceilings and convergence remain
unestablished.
