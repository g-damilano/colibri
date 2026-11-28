# EXP-PREFIX-SELECTIVE-RESTORE-G0-001 — logical subset feasible

Baseline `998b5edd8e568c125f84832c6abfc8da46337a98`. E143/M18.
Requirements R1 preservation, R3 minimum discriminators, R4 identity,
R6 deferred recipients, R9 incomplete closure.

**CPU G0 supports selective restoration of overwritten rows from a valid
checkpoint. Native asynchronous correctness and useful workload cost remain
unresolved. NO_CHANGE retained; no production candidate or timing.**

## Re-rank unresolved mechanisms

Qualitative information priority, not a fitted gain/cost score:

| Mechanism | Disposition against NO_CHANGE |
|---|---|
|NO_CHANGE|Deployment winner; retains existing qualification and rollback|
|Valid-prefix selective ring restoration|Selected distinct CPU discriminator: can committed position identify exactly which saved rows need restoration? Potential copy work is materially larger than the small output/score buffers, but latency fraction and real hit frequency are unknown|
|Output buffer reuse|G0 bound feasible; useful allocation cost unknown; do not repeat E142|
|Tokenizer selector / NR4 / serving boundary|G1 or preparation evidence does not repair failed controls or runtime/physical-interval admission; no new candidate timing|
|Prefix reclamation / static score shrink|Excluded by E139–E141; no retry|
|Q6 rolling loads / grouped projections / BF16 arithmetic / broad graphs|Prior closed hypotheses and deferrals retained|

This mechanism is **not** reclamation. Saved valid bytes, reservation sizes,
checkpoint eligibility and cache semantics are unchanged. It proposes copying
fewer bytes *back* from an existing valid checkpoint, not freeing it, truncating
it or skipping necessary hidden/logits restoration.

## Hypothesis and discriminator

Current `dory_prefix_before_write` sets one conservative dirty bit for any
write after the checkpoint. A dirty prepare restores hidden state and every
saved ring row. However successful token advances write physical row
`position % ring_capacity`, not arbitrary saved rows.

Hypothesis: with a valid identity-matched checkpoint at n and an exclusively
owned, nonfailed state whose committed next position is P, the rows requiring
ring restoration are:

```
{ t mod C : n <= t < P } intersect [0, min(n,C))
```

This circular interval has at most two sorted contiguous spans. If
`P-n >= C`, every saved row must be restored; if no saved row was overwritten,
none requires a ring copy. Hidden device state and host hidden/logits still
need the existing restoration when dirty.

Source anchors in `c/tools/dory_prefix_restore_g0.py::source_contract`
check saved-ring scope/physical layout, conservative dirty handling,
full saved-row restoration, hidden/logits preservation, successful position
advancement, failure invalidation/latching, cache modulo indexing and
last-loop slot alias mapping.

The CPU interval implementation is checked against an independent enumerated
set oracle over **7752** cases: capacities1..17, checkpoint n1..2C,
advances0..2C+1. Byte witnesses use two heads, K/V, three32-bit words per row,
arbitrary initial bytes and one/four aliasing writers at each position.
Compare **entire** restored K/V buffers, not just selected slices; checkpoint
bytes remain unchanged. This models aliasing writes, not recurrent arithmetic.

## Results and counterexamples

- 200 recorded byte witnesses,69120whole-buffer bytes compared: all equal.
- 8input hashes bind model/tests, prefix/state/resident/attention/serving
  sources and retained metadata.
- Actual metadata SHA:
  `398cd79a09dc9500d3245dc0132e109f10bf90eda0a47e25791337b5b82f1801`.
  Slot expansion agrees with prior72per_loop/27last_loop unique sliding rings.
- No native code, CUDA, inference, timing or serving request executed.

Illustrative *requested ring-copy payloads*, C1024, original four KV heads
and head dimension256. These are modeled geometries with state context8192,
not actual installed traffic or current device capacities:

| n / successful advances | Selected physical rows | per_loop original → subset bytes | last_loop original → subset bytes |
|---|---|---:|---:|
|19 /3|none|11206656 →0|4202496 →0|
|1023 /3|[0,2)|603389952 →1179648|226271232 →442368|
|1024 /3|[0,3)|603979776 →1769472|226492416 →663552|
|1053 /3|[29,32)|603979776 →1769472|226492416 →663552|
|1053 /1024|[0,1024)|603979776 →603979776|226492416 →226492416|

Each dirty restore still has10240hidden-device-copy bytes and the existing
host hidden/logits copies. Snapshot/save traffic and reservation remain
unchanged. Two spans may add region-descriptor/dispatch overhead compared
with one full copy. These counts are **not** measured bus traffic, bandwidth,
latency savings, physical VRAM reduction or an Amdahl end-to-end forecast.

Counterexamples/admission exclusions:

- Saving near the end of the first ring turn does **not** allow skipping all
  copies: n1023/advance3 already overwrites saved rows0 and1.
- Once advancement spans C, the candidate has no ring-payload reduction.
- A rewind, foreign identity, invalid checkpoint, failed device or unknown
  committed writes is not skip permission. Model admission refuses them.
- Failed/partial asynchronous work cannot be reconstructed from a stale
  position alone. Current failure latching/invalidation is necessary, not an
  asynchronous proof supplied by this CPU model.

E139/E140's retained protocol records include short full-prefix repeats and
cancelled extensions with protected checkpoints. They motivate looking at
valid restore work, but do not log per-slot writes, P or stream completion.
No measured eligibility/frequency or historical-binary/source equivalence
is inferred from their request totals or generic hit percentages.

## Verification and retained receipt

From `c/`:

```
python -m pytest tests/test_dory_prefix_restore_g0.py -q
5 passed, 9 subtests passed in 0.19s

python -m pytest tests/test_dory_prefix_restore_g0.py tests/test_dory_output_buffer_g0.py tests/test_dory_attention_scratch_g0.py tests/test_dory_prefix_lifecycle_evidence.py tests/test_dory_prefix_retirement_contract.py tests/test_dory_prefix_retention_g0.py tests/test_dory_lifecycle_g0.py -q
42 passed, 78 subtests passed in 0.92s
```

Private receipt: `Temp/opencode/dory-prefix-restore-g0-v1/g0.private.json`,
SHA `d6544fa36cc11290c9a37a61689d87f8926e357c6e6d5ee575ba4763d4518313`.
All8inputs rehash unchanged after recording. No failed test/native/timing runs
in this discriminator; previous negative receipts and consumed claims remain
unchanged.

## Gate decision and minimal next proof

**Logical byte/interval G0 passes; G1 is not selected or implemented.**
The interval model is not a CUDA retirement, stream-ordering, logits or
numerical validation receipt. No compensatory scoring of large byte counts
against those gates.

Before a native candidate is worth implementing:

1. Map every ring writer and frame/stream ordering through save, multirow
   prefill, cancelled extension, exact hit, extension hit and repeated restores.
   Confirm n/P can cover all scheduled writes or conservatively fall back to
   full restoration. Keep unknown/failed state fail-closed.
2. Specify per-head source/destination pitches for zero/one/two spans and
   admission/publication failures without altering saved bytes or ownership.
   Zero ring spans must not skip hidden restore or host logits.
3. Then, if selected, isolated G1 must compare full K/V, hidden and complete
   logits against full restore at cap boundaries, multiple wraps, both cache
   modes, batching, repeated restores and cancellation/fault injection.
   CPU witnesses alone do not discharge native CUDA correctness.
4. Only independently valid controls for a distinct admitted measurement
   scope could permit candidate performance measurement. Existing failed
   timing designs remain closed. No new measurement campaign is queued here.

Transfer M18's circular-write/intersection proof obligation only to recipients
with matched saved-ring layout, position semantics, aliasing and stream
ownership. Do not transfer the byte totals, traffic frequency or timing
expectations. Recipient campaigns remain deferred.

No G2–G5 acceptance, new qualified gain, real-workload latency/VRAM result,
matched ceiling, convergence or measured transfer saving is established.
