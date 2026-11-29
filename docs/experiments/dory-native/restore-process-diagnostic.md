# EXP-RESTORE-PROCESS-DIAGNOSTIC-001 — separate statuses; no compiler retry

Baseline `efffa436610bc4209093ba08135c28ae91932f08`; E150/M18.
Requirements R1/R3/R4/R6/R9.

**Implemented and CPU-qualified separate leaf/parent/owned-Job diagnostics.
Four controlled subprocess fixtures distinguish clean success, leaf failure,
retained descendants and timeout. No compiler retry or native release.**
NO_CHANGE remains installed.

## Recorder implementation and actual observations

`c/tools/dory_restore_process_diagnostic.py` has a closed CPU-fixture interface:
it cannot accept a compiler command or CUDA worker. A child waits for a nonce
until its private Windows Job has been assigned, then starts a fixed Python
fixture. Before the bootstrap exits, it persists the leaf exit independently.
The parent correlates nonce/mode/bootstrap PID, records parent exit and Job
counts separately, then verifies owned cleanup and file release.

The existing nonce-fenced private-Job helpers are reused unchanged. No unowned
process is enumerated for termination or touched. A deadline is a process-safety
bound, not a performance sample. Fixtures use blocked events rather than device
work. Default authorization is deny; only four fixed fixture modes exist.

Actual observations:

| CPU fixture | Leaf exit | Bootstrap exit | Job active at parent exit / after fixed grace | Cleanup verified | Gate |
|---|---:|---:|---:|---|---|
|zero|0|0|1 /0|yes|pass|
|nonzero|7|0|1 /0|yes|fail|
|descendant|0|0|3 /2|yes,forced owned cleanup|fail|
|timeout|unavailable|unavailable|unavailable|yes,forced owned cleanup|fail|

The active-count fields are measurements, not guessed process identities.
Transient counts at bootstrap exit are not final zero-ownership receipts.
The timeout's missing leaf status remains unknown, never converted to0.
The reused termination helper verifies Job count0 before closing the handle;
exclusive file-open checks then verify inherited handles released.

Acceptance requires **all**: leaf0,bootstrap0,active-after-grace0,no timeout
and verified cleanup. Forced cleanup after residual descendants does not
retroactively make the operation successful.

The E149 compiler failure remains **UNKNOWN between exit and descendant
causes**. These fixture results do not retroactively diagnose it, and no
“probably telemetry” or scheduling explanation is adopted.

## Four-worker design resolving the topology conflict prospectively

`four_worker_proposal` derives four immutable flag groups from the unchanged
E146 plan:

```
copy0/fused0: paired reference + candidate entry points,18synthetic paired cases
copy0/fused1: paired reference + candidate entry points,18synthetic paired cases
copy1/fused0: paired reference + candidate entry points,18synthetic paired cases
copy1/fused1: paired reference + candidate entry points,18synthetic +8actual-model paired cases
```

Totals: **4processes,72synthetic paired cases,8actual-model paired cases**.
Both role executions count toward the original total token-row/time limits;
this is not a way to double the16384token-row budget. All E146 comparison,
memory/cleanup,600second and no-timing limits remain required.

The proposed design uses one sealed controller/worker image per flag group
with distinct full-restore and selective host entry points, two disjoint state
generations, one owning host thread and one compute stream. It does not switch
cached flags or spend a second process start for the other role.

Required native integration, **not implemented or qualified here**:

- Replace the old immutable single-role start interface with a qualified
  paired-role router. Do not pretend calling that old start export twice works.
- Capture role, state generation, native sequence and actual entry-point
  identity at submission; route transitions must not add waits that mask
  pending save/restore semantics or mutate already queued arguments.
- Keep full restore as a separately auditable unchanged oracle; bind both
  entry-point/source identities inside the common executable and the same
  instrumented backend. Actual loaded-module and dispatch observations must
  corroborate the seal, not caller-written role strings.
- E147's “distinct worker hashes” rule intentionally rejects this common-image
  proposal. A separately reviewed identity contract is necessary; no old
  artifact pin or gate has been relaxed in this increment.

Thus the **proposed topology fits four starts**, while the old separate-role
design remains inadmissible. This is a disabled design, not an enabled revision
of E146 or native router correctness evidence. Do not silently increase starts,
omit blocks, or treat CPU fixture starts as an executed native campaign.

## Evidence and verification

Private receipt:
`Temp/opencode/dory-restore-process-diagnostic-v1/qualification.private.json`,
SHA `b8ec4d2b2f36042fd8bcf5ec735881e227b3f6c1b0250f5334c4097d51c0dcbc`.
It retains four per-fixture command/start/leaf/result/log directories and the
disabled proposal. Seven inputs bind recorder/tests, interpreter, unchanged
plan and the Job/file/termination helper sources. These are CPU fixture
qualification bindings, not a complete hermetic compiler environment.

From `c/`:

```
python -m pytest tests/test_dory_restore_process_diagnostic.py -q
3 passed, 7 subtests passed in 0.16s
```

Combined E149 suites plus the new diagnostic suite:
**76 passed,123subtests passed in1.78s**.

Tests reject nonzero leaf despite parent success, nonzero parent, residual Job
members, missing/timed-out exits, bool-as-exit-code and failed cleanup. They
verify unchanged original plan,4/72/8proposal accounting, rejection of an
eight-start cap, default-denied execution and refusal of a compiler fixture.
The four real CPU process fixtures are additionally checked by `qualify`;
three expected negative gate outcomes are not failed qualification tests.

No failed test/recorder qualification run in this increment. Prior failed
staging, compiler, PTX-bound and timing receipts and consumed claim remain
unchanged. No backend load, compiler attempt, CUDA call, serving request or
candidate timing.

## Revised queue

1. Adapt the recorder to a **sealed compile-only command**, retaining independent
   leaf/parent/Job statuses and strict cleanup, before another compiler attempt.
   The closed fixture interface is not itself a compiler runner.
2. Implement/qualify the paired-role router and reviewed entry-point identity
   contract for the four-worker proposal before native harness selection.
3. Only then qualify instrumented full-reference/build, trusted observed
   launch/fault/cleanup receipts and initialized-pair device admission. CPU
   process success does not satisfy those gates.

E146 stays disabled; native G1 unselected. Independent valid controls remain
mandatory before candidate timing; closed designs stay closed. Transfer the
diagnostic/non-upgrade rules and disabled topology only; recipient campaigns
deferred. No new qualified engine gain, real-workload latency/VRAM improvement,
matched ceiling, convergence or measured transfer saving.
