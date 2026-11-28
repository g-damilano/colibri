# EXP-NR4-FLOAT-CODES-ADMISSION-PREP-001

## Verified CPU increment

`nr4-g1-admission-tests.json`: **49 tests/57 subtests pass**.
No CUDA worker, device query, installed mutation or physical provider ran.
Native main and the Python/native process paths remain unconditional GPU HOLD.
Previously verified linked-code evidence is reused, not recompiled or timed.

`c/tools/dory_nr4_g1_admission.py` provides:

- file-only native command planning against the actual final linked
  executable/source/corpus identities;
- a **CPU-only** admission session for the existing ownership/monitor
  protocol, with identity sealing, bounded lifetime, permanent invalidation,
  pre-spawn attempt reservation, exact-root registration and cleanup release;
- final coverage-fence ordering after process cleanup/retirement, followed by
  a final checkpoint before accepting a CPU-simulation result.

The source main's unconditional HOLD is unchanged. The CPU session refuses
construction for a CUDA identity; the process adapter refuses native
execution before spawn even if a caller supplies synthetic grant metadata.
No source/provider in this increment is live-qualified.

## Process integration and failure handling

`ProcessAdapter` accepts an optional checkpoint/session hook:

1. Bind the exact request identity and check the monitor before spawn.
2. Reserve a start attempt before `Popen`, including failed attempts.
3. Create the waiting bootstrap, assign its private Job, obtain exact
   PID/creation-time/executable identity, then register it.
4. Check again before releasing stdin startup and throughout bounded waiting.
5. On any failure, clean up the private Job/process. Notify ownership release
   even if final `poll`/`kill`/`wait`/pipe cleanup throws; unverified cleanup
   must not retire a root or qualify the generation.
6. Recheck artifacts/inputs and monitor after cleanup. Only then accept the
   report/output; finalization separately fences the cleanup cutoff.

Every adapter failure invalidates its CPU session, including malformed
results, process errors, revocation, deadline and cleanup failures.
Cleanup release remains possible after expiry/revocation; that is cleanup,
not continued authority. No automatic restart or fresh baseline is provided.

Tests use **actual `MonitorState` and `WorkerRegistry`** driven solely by CPU
fixture observations and simulated coordination/interval evidence. Real
Job-contained CPU stand-ins test registration/retirement and process-tree
cleanup. The finalization double exercises protocol ordering but is **not**
the actual threaded `BoundedMonitor.fence` or real physical coverage.
Existing monitor semantics (including preservation, lease/latch checks) are
reused; no new installed-serving preservation evidence is claimed.

Adverse tests cover revocation before target startup, revocation during a
worker→child→grandchild tree, request-seal drift before spawn, cleanup failure
that leaves ownership unretired, final watermark failure, expiry, permanent
invalidation, native-session denial and the ninth-start rejection.
The process-cleanup exception test injects a final wait error after actual
Job termination; it does not qualify every possible OS cleanup failure.

Existing private-process watchdog/log limits remain sampled limits, not hard
disk quotas. Hook providers must obey the existing bounded/nonblocking monitor
contract; this harness does not forcibly cancel arbitrary blocking Python.

## Minimum discriminating plan versus full corpus cost

The current128-case corpus × macro0/1 pair requires **256 bootstrap
invocations**, plus their target processes. The existing registry caps a
generation at **eight root registrations**. A full run therefore needs at
least **32 generations** under that contract, not one implicit long lease.
This is a planning count, not measured GPU time or approval of those batches.
Successful finalization/cleanup, scope-matched coverage and explicit ownership
would be required for each future generation. A failed generation cannot be
reset/rebaselined to erase its evidence.

To reject a bad candidate before paying that full cost, the file-only plan
includes a **four-pair/eight-start falsification screen**:

| Fixture | Format | I | S | Runtime nr | Input pattern |
|---|---|---:|---:|---:|---|
| NR4-G1-009 | Q5_K | 512 | 2 | 2 | finite range |
| NR4-G1-098 | Q6_K | 4096 | 3 | 3 | cancellation |
| NR4-G1-028 | Q5_K | 2560 | 5 | 4, tail1 | finite range |
| NR4-G1-100 | Q6_K | 4096 | 5 | 4, tail1 | mixed |

The shared-memory budget remains the fixture's assumed99KiB scenario, not
a newly queried device limit or proven device-index/UUID mapping.
It covers both formats, runtime nr2/3/4 and partial row/output groups without
making the full corpus factorial. It is **not complete device G1**, omits
several adverse cases/alignment boundaries and earns no promotion/full-model/
G2 credit if it eventually passes. Reject/repair on any mismatch; expand only
if the early result warrants the remaining cost. Unchanged NR1 code identity
remains reusable offline evidence, not a fabricated new device observation.

`nr4-g1-admission-plan.json` records the actual identity-bound native plans
(private root `Temp/opencode/dory-nr4-admission-plan-v1`). All commands are
argument lists with absolute paths; planning writes no output directories
for workers, launches no process and creates no grant. Current-source replay
matches the stored plan bytes. Screen/full plans remain HOLD.

## Chronology, decision and next gate

An initial test collection syntax error and a wrong expected exception type
were repaired; neither was a device/runtime regression. Independent review
then found that checking the cap only at registration could spawn a ninth
bootstrap, and that a process-wait cleanup error could skip ownership
notification. Both were repaired and regression-tested before publication.

CPU admission-protocol preparation passes. **Live admission and NR4 device
correctness/performance remain UNQUALIFIED.** NO_CHANGE stays installed.
No timing, convergence, hardware ceiling, recipient result or search-cost
saving is inferred from these tests.

The next unresolved discriminator is a reviewed, independently qualified
physical interval provider plus exact device mapping, owner-authorized idle
exclusivity and native admission/process wiring. The existing WDDM snapshot
probe reports incomplete coverage and cannot satisfy this even with a grant.
Do not paper over that gap by replaying CPU doubles, widening sampled-idle
claims or automatically allocating32 batches.
