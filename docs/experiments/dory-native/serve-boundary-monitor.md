# EXP-SERVE-BOUNDARY-001: latched monitor adapter

Decision baseline:`9bbf2dd6d4a921b7e2035d2b10226b86fbdb8387`.
Requirements: ROADMAP R1/R2/R3/R4/R6/R9.

## Decision and verification

**CPU monitor/controller qualification passes; live admission remains HOLD.**
`serve-boundary-monitor-cpu.json`: **85 tests/128 subtests passed**,
including the monitor's stale/transient/cleanup and lifecycle cases.
No GPU inference, installed mutation, exclusive grant or performance gain.

New implementation:`c/tools/dory_boundary_monitor.py`.
Controller hooks in`c/tools/dory_boundary_controller.py` register ownership
before native startup and require a final coverage fence.

The fresh read-only physical probe **failed its .75-second query budget**:
TimeoutError, observed elapsed~.816s. See`serve-boundary-monitor-probe.json`.
That elapsed includes timeout/return overhead, is not a serving measurement,
and was collected alongside CPU tests. Do not infer GPU slowness, idle state,
or current process inventory from the incomplete query.
No automatic retry or larger timeout was used to turn this into a pass.

## What the adapter establishes

- `ExclusiveGrant` is separate, explicit owner coordination for the exact
  controller identity and complete device UUID inventory, with bounded validity.
  Idle snapshots, zero utilization and residency never issue a grant.
- One reader, bounded read/cadence/age/gap/lifetime configuration; ordinary
  sampling returns a detached cached snapshot without external I/O.
  Nested provider data is bounded before copying outside the publication lock.
  Cache publication does not wait for the reader.
- Every observed failure is permanent for the generation: malformed/late data,
  stale historical gap, source error/overrun, device or controller identity
  change, installed counters/incarnation/state change, foreign GPU attachment,
  dropped/reset interval evidence, lease loss or cleanup failure.
- A permanently visible invalidation flag prevents a previous positive cache
  from bypassing an already latched failure while another thread owns the lock.
  The exact stale-positive-cache sequence is a regression test.
- Restart/reset/rebaseline is prohibited. Returned dictionaries cannot mutate
  internal baselines. Stop, start failure, reader death and a previously
  qualified reader hanging all reject subsequent admission.
- Source I/O that ignores its timeout cannot block sampling or cause parallel
  retries. Shutdown is bounded; a reader that fails to stop is a hard failure,
  not a successful teardown. Python cannot forcibly cancel arbitrary reader
  code; such a source is not live-qualified.

### Complete evidence is not a polling claim

Positive admission requires an independently qualified **interval-evidence
provider**: identity/generation, contiguous sequence/watermark coverage and
zero dropped events. Installed absence also requires explicit listener-scope
and lifecycle provenance. Incomplete or snapshot-only coverage is unknown.

The supplied`ReadOnlyProbe` reads API ownership/health/epochs and NVIDIA UUID/
process snapshots with limits, forwarding no credentials to its results.
It explicitly reports **coverage.complete=false** under WDDM. It does not
whitelist graphical contexts or claim lossless process/activity accounting.
Consequently **this probe cannot admit a live campaign even with a grant**.
CPU-double interval evidence exercises the protocol; it is not a real provider.

## Private worker ownership and cleanup fence

The controller registers the exact worker `(PID, creation time, executable)`
after Job assignment and **before** releasing the startup gate.
No blanket authorization of all controller descendants or process names.
The source verifies ancestry rooted in those registered identities.

Retirement occurs only after verified Job/process-family cleanup. Historical
identity records are bounded to eight workers and authorize only observations
whose collection began before retirement. A fresh post-retirement attachment
or PID reuse is rejected; a genuinely in-flight snapshot can be correlated.
Unverified cleanup stays latched and does not release the ownership record.

An ordinary fresh cache could still predate cleanup. The controller therefore:

1. finishes private cleanup and restoration/preservation verification;
2. records a monotonic cutoff;
3. waits at most one second, and never beyond the global deadline, for a
   complete observation **and interval watermark through that cutoff**;
4. performs the final identity/activity check before assigning success.

Missing fencing is rejected before acquisition. Failure during fencing
persists failed evidence even when all16 requests completed and restoration
was verified. Monitoring remains active through this barrier.

## Tests and review chronology

Focused CPU cases cover:

- contention→healthy and stale gap→fresh without clearing failures;
- completed-between-poll requests, restart epochs, new model/device/identity;
- missing/expired/non-coordinated authority, incomplete WDDM data, sequence gaps;
- exact registered roots, PID reuse and retirement bounds;
- late cleanup contention, fence timeout and valid post-cutoff evidence;
- malformed models/absence, oversized nested data and bounded failure history;
- hung/dead readers, nonblocking sampling, stop-before-start and start failure;
- real CPU private-worker registration before gate and Job/grandchild cleanup.

Static challenge exposed final-fence, bounded-copy, retired-root and malformed
provenance gaps; those were repaired before final qualification. A later review
found the stale-positive-cache latch bypass; permanent invalidation and its
exact regression were added. These were CPU proof gaps, not GPU regressions.
Early uncommitted stages have no invented source digests or performance data.
The final receipt pins the tested source hashes and scoped command.

## Revised queue and transfer

NO_CHANGE remains incumbent. Native/HTTP latency remains unmeasured.

The monitor state machine and controller integration are CPU-tested, but the
stock physical source is **not operationally or evidentially qualified**:
the bounded probe timed out, WDDM interval completeness is unknown and no
exclusive lease exists. Do not run the capped campaign using this fallback.
Do not stop unrelated GPU processes.

Reopen serving measurement only with a qualified bounded device/process/event
provider and an owner-authorized exclusive window. A source replacement must
prove interval completeness and teardown coverage, not just increase timeouts.
While that gate is held, prefer the independent packed-code/compiler CPU G0
over repeatedly probing residency or expanding this into an unbounded telemetry
project. Matched hardware ceilings, real-agent latency and measured transfer
search savings remain open.

Transferable recipes: latched failures, exact root registration, frozen
baselines and cutoff fencing. Architecture-specific adapters remain Dory
prompt/profile/prefix contracts; Windows containment and WDDM exclusions are
platform-specific. No recipient campaign or measured transfer saving occurred.
