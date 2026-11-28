# EXP-CPU-TOKENIZE-DUAL-CPU-001 — native/protocol CPU qualification

Baseline: `831d5ad662f620c48146c399abbe1647be375406`.
Requirements R1 preservation, R2 attribution, R3 bounded diagnostic,
R4 identity/reference, R6 deferred recipients, R9 incomplete closure.
Evidence E128/E129; M15.

**Native recorder/protocol CPU qualification passes using synthetic counters
and an encoder stub. Real image built/offline inspected, NOT executed.
No tokenizer timings, actual counter readings, model/GPU run or promotion.**

## Implementation against the seal

`c/tests/dory_tokenizer_dual_counter.c` implements the reference-only worker
against proposal SHA `113e94c2…`, unchanged from E126/E127:

- Only `tok_encode`; no selector/index candidate, backend or model load.
  Frozen long/short byte lengths and complete output IDs are checked.
  Caller output is preallocated; guards and full IDs are checked outside
  each batch's span. Each call's returned count is checked inside the loop.
- Positive QPC frequency, 1025 calibration reads, observed minimum positive
  tick <=1us; sticky invalidation for failed/backward readings or changed
  thread identity. QueryThreadCycleTime receives GetCurrentThread(), not a
  foreign handle; GetCurrentThreadId is checked on each counter read.
- QPC brackets the start/end cycle queries. Logs retain integer endpoints
  and raw cycle counts. Cycle counts are never converted to elapsed time.
  The secondary interval includes query fringes, not exactly the QPC span.
- Fixed eight warmups/eight 64-encode batches, sealed per-worker pair orders,
  early/late epochs; same timer/bracket/noise limits and first-failure stop.
  Native self-deadline14s includes load/warmup. A failure before a complete
  record exits nonzero with retained logs; a recorded failure emits a terminal
  decision and no later batch.
- Complete frames include exact counts, observed batches, stop decision and
  zero candidate encodes. Python recomputes decisions/signatures against the
  existing offline model, not native footer claims alone.

`c/tools/dory_tokenizer_dual_counter.py` provides source-bound build,
offline identity preparation, decoding, and a **synthetic-only** nonce/Job
qualification path. It binds exact reference assets and complete vectors,
revalidates inputs in the child after nonce release, bounds logs/deadlines,
requires exit zero/zero active descendants/empty stderr, terminates only the
owned Job and verifies log release. Failed exits/invalid logs remain private.

`run()` and the original proposal's `release()` still unconditionally deny.
A real build receipt cannot use the synthetic qualification entry. There is
no activated live campaign controller; the 75s campaign controller remains
offline-mode qualification evidence. Qualification does not silently flip
the original proposal's disabled flags or qualify G2 controls.

## CPU evidence — no real clock or tokenizer measurements

From `c/`:

```
python -m pytest tests/test_dory_tokenizer_dual_counter.py tests/test_dory_tokenizer_cycle_proposal.py tests/test_dory_tokenizer_selector_g1.py tests/test_dory_tokenizer_match_model.py tests/test_dory_tokenizer_baseline.py tests/test_dory_serving_boundary.py -q
46 passed, 154 subtests passed in 5.50s
```

The tests compile the **actual recorder source** against
`dory_dual_counter_fake_windows.h` and a deterministic encoder stub that
replays the existing 22/1047-ID vectors. Neither Windows QPC nor thread-cycle
APIs nor the real encoder are called by this synthetic image. All four worker
orders complete correctly with synthetic stable data; they remain explicitly
G2-unqualified.

Native cases cover frequency, coarse/stuck/backward/failed QPC, changed thread
identity, failed cycle query before encoding (zero calls) or after a batch,
stuck/backward/wrapped cycles, zero/short/long wall spans, query-bracket
overhead, native deadline, warmup/batch IDs, per-call counts and head/tail
guards. Wall-only, co-moving and opposed synthetic excursions stop at the
first pair; median/drift failures are recomputed exactly.

Actual Windows Job cases use only that synthetic image: success, timeout,
an exiting intermediate leaving an owned descendant, bad exit, malformed
JSON, excess output, failed Job assignment before release, input drift after
assignment/before child validation, and cleanup-error invalidation. Failed
assignment/drift leave empty stdout; timeout/descendant/error logs can be
renamed after termination. No unowned process is stopped. Source-bound test
manifests are accident-prevention/provenance fences, not malicious-code
attestation or OS-level immutable file locks. Log caps are sampled, not quotas.

The initial targeted test run skipped the not-yet-created real offline build;
the final command has no skips. There were no failed test/build runs, no
tokenizer timing trial and no retry in this increment. Temporary synthetic
builds are removed by test cleanup; their generating sources/tests are
published. No elapsed test-suite duration is interpreted as tokenizer cost.

## Offline real build and identity

Same qualified GCC/flags, sanitized environment, bounded compiler Job.
The real PE imports QueryPerformanceCounter, QueryPerformanceFrequency,
QueryThreadCycleTime and GetCurrentThreadId; no CUDA imports. The current
thread pseudo-handle is used in source. Import checks alone do not prove
source behavior; the build receipt binds image, command and source dependencies.

Private root: `Temp/opencode/dory-tokenizer-dual-counter-v1`.

- Image: `df8ea0df3bddb118df8c834d068bfba19b383d4018179481e432b943bff5cf9e`.
- Build receipt: `a17c5ee201a964332e50f5eb214048fc7293cf1228e20af508c11ba26868fc0e`.
- New 55-file identity: `313dbbae074bb493ddb0a4b1fbedb8e2de9a68d94dbc05d39b40a3b239eed32c`.

The new identity includes the original48files plus the frozen prior identity,
G1 receipt, new recorder/adapter/proposal and real image/build receipt.
All bindings verify. Old noise receipt `2399039c…` and isolated G1 evidence
remain unchanged. The new image has never been launched. Actual counter
runtime behavior, query cost and desktop stability remain unqualified.

## Interpretation and next action

The sealed recorder's counter/frame/gate logic and synthetic Job path are
supported in this scope. This is **not** independently stable live reference
controls, a scheduling diagnosis, a tokenizer performance result or G2.
Existing 7.498% noise and failed timing design remain closed negative.

Next reassess the single distinct reference-only diagnostic's information
value and separately activate/CPU-qualify its live release fence/controller
against the55-file identity, if selected. The current helper cannot release
it. Do not retry the old RR design, change warmup/thresholds, convert cycles
to time, or time the G1 candidate. Even a successful diagnostic cannot replace
future independently qualified G2 controls.

NO_CHANGE remains installed. Production tokenizer/renderer/engine, strict
reference/admission and qualified profile are untouched. Integration/G3–G5,
real workload latency/VRAM gains, matched ceilings, convergence and measured
transfer savings remain undone. Transfer protocol/unit discipline only after
recipient ownership/counter/platform mapping; recipient campaigns and upstream
PR remain deferred.
