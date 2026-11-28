# EXP-PREFIX-LIFECYCLE-EVIDENCE-001 — eligibility unestablished; defer

Baseline: `2f92ddf63b8639d356e50ff696006596fb332a8f`.
Requirements R1 preservation, R2 workload eligibility, R3 bounded evidence
reuse, R4 ownership/identity, R6 deferred recipients, R9 incomplete closure.
Evidence E139/E140; M16.

**Retained-evidence mapping passes; persistent invalid-checkpoint eligibility
is not demonstrated. Defer backend implementation. No new serving/native,
GPU, inference or timing run. NO_CHANGE remains installed.**

## Accessible evidence and limits

`c/tools/dory_prefix_lifecycle_evidence.py` performs read-only bounded parsing:

- Four published native prefix protocol/cancellation reports: both cache
  modes, ordinary repeated/branch/replay/cancel/recovery and prefill cancel.
- Sixteen corresponding private stderr files: eight enabled/eight disabled
  feature blocks. **All16 hashes match the original published receipts**;
  all native diagnostic rows reproduce their published arrays exactly.
- Two API reports and their two retained public logs, plus two serving
  reports that contain outcomes but no ownership diagnostics.
- Six bound analyzer/producer/runtime source files.

Total32file bindings,16feature groups,64case-associated native diagnostics
and17API diagnostics: **81records**. This is a selected finite qualification
corpus, not exhaustive machine logging or a representative real-user traffic
sample. Numerical prefix harness/build logs and the synthetic G0/model
receipts are not treated as actual serving ownership windows.

Native reports retain engine SHA `68ff332d…` and backend identity.
API reports lack an engine SHA. Current producer/source hashes are retained;
they do **not** attest historical binary/current-source equivalence or
equivalence to the installed engine. Case mapping is checked against schema,
diagnostic order, prompt counts and exact raw stderr. Interpretation remains
current-source-consistent and scope-limited.

## Event boundary map

The unchanged current serving source orders:

`prepare -> ACCEPT -> prefill -> conditional save -> diagnostic -> decode -> DONE/error`.

On a normal miss, prepare resets/invalidates, then successful uncancelled
prefill saves before the diagnostic. Any logical invalid interval is
**request-bound in event order**, not established as quantitatively brief.
Overall request TTFT/total times are not exclusive invalid-window durations.
The mapper deliberately does not use them as retirement time evidence.

On reuse, the checkpoint must be protected at prepare. Dirty restore/copy
work can be queued; client cancellation alone does not invalidate the saved
checkpoint. The source can preserve an old checkpoint through a cancelled
extension. Conversely a failure during decode can invalidate **after** the
diagnostic; the diagnostic alone does not describe final idle-state validity.

The records do not provide owner/generation IDs, valid-bit transitions,
exact invalid/idle interval boundaries or stream completion receipts.
Neither HTTP200, `cache_hit_percent`, RSS, nor aggregate GPU health memory
supplies those fields. In particular native repeated cases report reuse while
their generic `cache_hit_percent` remains0; that field is not a prefix owner
validity signal.

## Classification result

| Count | Evidence classification | What it supports / does not support |
|---:|---|---|
|24|COMPLETED_MISS_RESAVE_PATH|Case-associated normal misses follow re-save before the diagnostic in the source map. Not evidence of a persistent invalid idle owner or measured interval |
|48|PROTECTED_REUSE_AT_PREPARE|40native+8API reuse diagnostics; protect checkpoint rather than reclaim it. Not proof of post-request quiescence |
|9|UNJOINED_MISS_STATE_UNKNOWN|API diagnostics cannot be reliably joined to exact outcome/validity. Unknown is not eligible |

Eight feature-disabled native groups have no prefix diagnostics, as their
matched raw stderr confirms. The two serving summary reports do not add
ownership/interval evidence.

Both native **prefill cancellations are extensions**: prompt531,reused19,
then prompt19,reused19 on recovery. The cancelled request did not demonstrate
an invalidated old checkpoint: recovery positively reuses it.
Do not reclaim it merely because the request was cancelled.

A divergent miss cancelled before DATA could instead leave an invalid
checkpoint reservation. The parser's adverse fixture covers that potential
event class, but **none occurs in these selected native records**. Even
such a record would need owned reservation, persistence and completion
evidence before satisfying the retirement contract.

## High water is visible, but not invalid-owner eligibility

In `prefix-api-per_loop.log`, context2048, the prompt22/reused0 diagnostic
reports12976128ring-copy bytes and358623232total device-reservation bytes
(line26). Prior larger requests report the same reservation.
This is real retained-log support for high-water reservation, distinct from
the previous descriptor-only G0. It is **not** an invalid-owner duration,
stream-retirement proof, physical VRAM reduction or permission to free valid
checkpoint storage.

The unjoined API record has no engine SHA/request ID/valid flag or event
timestamps. Its source-consistent explanation includes a new short checkpoint
with grown reservation; current contract forbids evicting that valid state.
Do not force a safe-reclamation conclusion from byte-counter slack.

The last_loop API log instead starts at context128 and reports device10240,
ring-copy0, consistent with no overwritten-ring snapshot target. Do not
transfer its context or apparent headroom to context2048/per_loop.
Native context2048 records and API context128/2048 remain separate streams.

**Persistent invalid windows demonstrated:0 in the selected corpus.
Actual workload eligibility:UNKNOWN, not a measured zero rate.**
No invalid interval duration or completion evidence is established.

## CPU verification and retention

From `c/`:

```
python -m pytest tests/test_dory_prefix_lifecycle_evidence.py tests/test_dory_prefix_retirement_contract.py tests/test_dory_prefix_retention_g0.py tests/test_dory_lifecycle_g0.py -q
26 passed, 43 subtests passed in 0.57s
```

New tests cover same-line/interleaved diagnostics, malformed byte/reuse fields,
positive native reuse despite generic zero hit stats, complete miss/re-save,
cancel-before/after-DATA ambiguity, cancelled protected extensions, current
source event order, case-array association, actual retained32file mapping,
missing private logs staying unknown, and corrupt hash/order rejection.
Missing data never becomes proof of no pending users or successful release.
There were no failed test runs or new performance trials.

Private mapping: `Temp/opencode/dory-prefix-lifecycle-evidence-v1/mapping.private.json`,
SHA `f6fda564efbe1e407f7d437a72702b81bd4267f513f6c49a500f2f78c9e2ff3e`.
All32bound files rehash unchanged. Observations retain source file/line or
group/case pointer and diagnostic values, not request payload text.
Both failed CPU timing receipts and the consumed diagnostic claim remain
byte-identical. No server/engine process was started, contacted or interrupted.

## Decision and reopen criteria

**Defer M16 backend/reclamation implementation; G1 remains unselected.**
The retained data supports reservation persistence but not the contract's
decision-relevant invalid-window eligibility. Existing checked-release
acknowledgement gap independently remains HOLD. Neither unknown can be
compensated by a large logical byte count.

NO_CHANGE stays deployed. Do not spend backend implementation effort or
change valid cache semantics on these records. Reopen only with new
decision-relevant evidence tying an owner/generation's invalid transition,
reserved buffers and idle persistence to real workload boundaries, plus
successful retirement/checked-release proof. No new collection/telemetry
campaign is authorized or queued by this analysis; privacy/payload and serving
compatibility must be declared before any future instrumentation.

Next re-rank other feasible frontier information against engineering cost.
Do not retry the completed timing designs or use synthetic hit rates as
traffic estimates. Full-model/default gains, G2–G5, actual latency/VRAM
improvement, matched ceilings, convergence and measured transfer savings
remain unestablished. Transfer the observability exclusions and preservation
rules, not eligibility/gain claims; recipient campaigns/upstream PR deferred.
