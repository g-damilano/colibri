# EXP-OWNED-JOB-IDENTITY-001 — collector qualified; residual identified

Baseline `a3fbe48a527d63ada68e0d349e48956db5a0b371`; E152/M18.
Requirements R1/R3/R4/R6/R9.

**Job-only collector CPU qualification passes. One subsequent sealed compile
returns compiler0/wrapper0/bootstrap0 but still fails the unchanged residual-Job
gate. Its residual is observed as the private MSVC toolchain's `vctip.exe`.**
Final owned cleanup verifies; no build acceptance, native G1 or timing.
NO_CHANGE remains installed.

## Collector and safety boundary

`c/tools/dory_owned_job_identity.py` uses only the supplied private Windows Job:

1. Query its bounded process-ID list (maximum128), without global enumeration.
   Incomplete/changing/oversized results remain unknown, not a partial success.
2. Open a query+synchronize handle once; verify handle PID and explicit Job
   membership **before reading executable identity**.
3. Read process creation FILETIME and require generation not older than the
   fenced bootstrap owner; require liveness.
4. Query executable path and bounded on-disk SHA256.
5. Recheck PID, membership, creation time and liveness on the same held handle.
   A race or failed query returns UNKNOWN with no identity attribution.
   Never reopen a possibly recycled PID to complete the observation.

All query handles are closed. Only private Job termination is used for compile
cleanup. Paths and PIDs remain in private receipts; no command lines,
environment contents or unrelated process images are collected.
The hash describes current **on-disk executable bytes**, not loaded-memory
attestation. A Job snapshot is not an atomic global-process history.

## CPU qualification before compilation

`c/tools/dory_owned_job_qualify.py` starts one nonce-fenced CPU fixture in a
private Job. It captures owner generation while the fixture is blocked before
work. Observations identify Job-owned `python.exe` and `conhost.exe`, with
creation times and executable hashes. An independently created CPU fixture,
owned by the test but **not this Job**, is rejected before image access.
Both the private Job and the test's own nonmember fixture are cleaned.
No unrelated process is terminated.

Unit adverse cases cover foreign membership, PID mismatch/reuse, a generation
older than owner, exit-before-read, post-open identity race and incomplete Job
query. They verify no image/hash access on failed initial admission, no PID
reopening and handle closure.

CPU receipt:
`Temp/opencode/dory-owned-job-identity-cpu-v1/qualification.private.json`,
SHA `c3a8d85b413367b5789cee4f99fe4983d798420ae0a03d139aa167e1f016df4a`.
Four selected qualification inputs bind collector/generator/tests/interpreter;
the later compile separately retains the unchanged E151 helper/input chain.

## Isolated compile adapter and current observation

The original sealed E151 adapter is unchanged. A deterministic private copy
adds only owner-generation capture and identity collection before termination,
using reviewed single-occurrence insertion anchors. Tests compile its Python
syntax and verify the original exit gate and0.5second grace remain intact.
Complete identity collection adds a prerequisite; it cannot weaken acceptance.

This copy records49input bindings and retains E148's exact instrumentation
source, strict object-only command and old tool pins. The adapter-envelope
binds generated source, generator, collector, CPU qualification and actual
compile receipt. No artifact pin, worker budget or disabled G1 plan changed.

| Current attempt | Result |
|---|---:|
|Compiler/wrapper/bootstrap exits|0 /0 /0|
|Owned Job at exit /after fixed grace|2 /1|
|Identity collection before cleanup|complete;one held-handle identity|
|Member executable|`vctip.exe`,under private MSVC14.44.35207 tools|
|Member on-disk SHA256|`c344a9dba77c62d271abb0a982486cfc9ae26b1f96dda6f5ec02703ff55526e6`|
|Owned forced cleanup/file release|verified /verified|
|Build acceptance|**false**|
|Backend loads/GPU execution/timing|0 /0 /0|

The private member record retains PID and creation FILETIME. The bootstrap
generation lower bound is checked in-process; the current compile JSON does
not serialize that owner anchor separately. Do not claim independently
replayed lower-bound arithmetic or a complete process-tree/parentage proof.
Future accepted controller receipts should retain that explicit anchor too.

Observed identity narrows **this attempt's** residual. It does not establish
why the process persisted, its direct spawning parent, what it was doing,
or whether earlier unobserved members were the same executable. No telemetry,
scheduler, frequency, CUDA or allocator cause is inferred from a filename.
There is no whitelist or exemption for the identified member.

Private compile receipt:
`Temp/opencode/dory-restore-identity-compile-v1/build/compile.private.json`,
SHA `a8b891d54512bfdd3e6df639c302c75f8b1f4a8d1c31b4af64322c79b5f92976`.
Envelope `.../collector-adapter.private.json`,
SHA `7b62375bece56bbd7d517cadb9fe6488334be85bd313ad15cde871083251a816`.
Object SHA:
`2efeee575eb96e9f852a00068dcb674eb7aa880e8978a0b88fc67bc15ab38123`.
It was not linked, loaded, numerically tested or promoted.

## Verification

From `c/`:

```
python -m pytest tests/test_dory_owned_job_identity.py tests/test_dory_owned_job_adapter.py -q
5 passed, 4 subtests passed in 0.27s
```

Combined E151 suites plus these two suites:
**85 passed,139subtests passed in2.24s**.

The actual CPU fixtures and one compile are additional recorded observations,
not mocked native success. No failed unit test; the compile's negative
`passed:false` receipt remains negative despite successful unit qualification,
compiler exits, object production and eventual cleanup.
Previous failures and consumed timing claims remain unchanged.

## Next discriminating work

Do not rerun the compiler or lengthen grace to obtain a pass. Investigate a
supported, **per-build/private-toolchain** way to avoid or correctly complete
the observed auxiliary process, with source/documentation evidence before a
targeted change. Do not guess environment flags, disable global services,
kill unowned `vctip` processes or waive the zero-residual gate. Preserve the
explicit owner-generation anchor in the next controller revision.

Only a justified, sealed controller/toolchain change can motivate a later
compile attempt. Instrumented reference/harness pairing, paired-role native
router, actual launch/fault/release provenance and initialized device lease
remain unqualified. G1 stays unselected; no candidate timing without valid
independent controls. Transfer Job-scope/generation/race exclusions and this
scoped observation, not a universal compiler fix. Recipients deferred.

No new qualified gain, G2–G5 acceptance, real-workload latency/VRAM result,
matched ceiling, convergence or measured transfer saving.
