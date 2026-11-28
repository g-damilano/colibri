# EXP-PREFIX-RESTORE-PREFLIGHT-001 — partial CPU harness qualification

Baseline `9c5d1241eaf5a66ea0fd6fe105dc6dbc41a978ff`; E147/M18.
Requirements R1/R3/R4/R6/R9.

**Disabled receipt/preflight verifier CPU tests pass. The native correctness
harness is NOT qualified; native start and G1 remain HOLD.** No worker build,
CUDA/device query, backend load, native process, serving request or timing.
NO_CHANGE retained. This is an implementation increment to E146's admission
layer, not another interval/byte-model result.

## Implemented checks

`c/tools/dory_prefix_restore_preflight.py` has no execution/release entry point.
It provides bounded receipt validators, plus a real available-evidence audit:

| Area | Implemented refusal conditions | Remaining native obligation |
|---|---|---|
|Artifact pairing|Actual file bytes must match bindings; both roles and closed artifact fields required; workers distinct; backend and CUDA runtime must match exact qualified hashes|Seal reference/full and selective worker builds, source manifests and loaded-module receipts; file hashing does not qualify source or build provenance|
|Launch verification|Contiguous nonce-bound events; both roles initialized before launch; exact plan/worker/backend/runtime identities; fresh PDL0 selector state; ordinary launches on one nonlegacy stream per role; all seven sites required|Trusted native hook source, hook coverage and actual loaded/launch observations. An environment-only record fails|
|Fault injection|Eight unique status-return seams: preflight,hidden,K/V span1,K/V span2,submit,completion. Refuse real device/driver fault injection, fake success, retry or failed-buffer reads. Preflight must enqueue0; later failures require invalid prefix and latched device failure|Instrument and qualify real API seams without changing kernels or inducing device faults; synthetic status tests are not real lost-device cleanup|
|Cleanup|Private Job membership, no unowned process interference, active-job count0, controller handles closed and files released; completion/release must report checked success|Actual Job/process observations and checked CUDA release provenance. A call to existing void `cc_free` is not a checked acknowledgement|
|Device admission|Bind UUID/pair/owner/clock; lease must cover complete first..last interval; require sufficient **initialized** payload,not allocation-only; refuse foreign interference or display/driver mutation|Qualified admission provider and actual bounded pair lease; JSON declarations alone cannot qualify it|

Launch-site coverage is a whole-plan requirement. A single fused-only block
does not have to launch fallback kernels artificially; combine the qualified
blocks under the same sealed run identity before whole-plan validation.
Never add a synchronization between pending operations just to make a receipt
pass. Budget, comparison and no-timing requirements remain E146's unchanged
sealed plan.

All positive fixture validators return **provenance unqualified**. They check
what a valid receipt would have to contain, not whether caller-authored JSON
is trustworthy. `audit_available` contains no branch from a positive fixture
to native authorization. There is no trusted native evidence root yet.
Source/build provenance, instrumentation qualification and actual controller
observations must precede any future release implementation.

## Real available-evidence result

The unchanged disabled plan SHA is
`a7d7712983d66d5a9974c056efafc694350b513094793290c5e615d6cf5ba076`.
The actual preflight rehashes the exact retained backend, the E145 receipt
and **all15of its transitive input bindings**, not just a successful JSON flag.
Its new sealed inventory has18files.

Result:

```
decision: HOLD_BEFORE_NATIVE_START
live_release_available: false
native_harness_qualified: false
G1_selected: false
fixture_receipts_can_release: false
native_runs/GPU_runs/timing_runs/serving_requests: 0/0/0/0
```

Six missing trusted evidence classes:

1. Sealed full-restore worker and build.
2. Sealed selective worker and build.
3. Qualified native launch hook and loaded-pair receipt.
4. Qualified status-injection seams.
5. Checked native completion/release and owned-cleanup receipt.
6. Initialized-pair device lease from a qualified provider.

“Missing” means unavailable as trusted inputs to this workflow, not a claim
that every machine directory has been searched. Existing qualified serving
binaries are not retroactively labeled qualified selective-restore harnesses.
The serial lease covers the owned experimental workload; it does not grant
permission to stop Windows rendering or unowned device processes.

The existing unchecked-free gap is relevant again to **harness cleanup
evidence**, not a reason to alter production frees or reclaim valid prefixes.
Neither a mock's checked-success string nor empty Job accounting proves
physical device releases. Real lost-device handling stays separately unresolved.

## Verification and retained receipt

From `c/`:

```
python -m pytest tests/test_dory_prefix_restore_preflight.py -q
8 passed, 26 subtests passed in 0.25s

python -m pytest tests/test_dory_prefix_restore_preflight.py tests/test_dory_prefix_restore_launch_audit.py tests/test_dory_prefix_restore_contract.py tests/test_dory_prefix_restore_g0.py tests/test_dory_output_buffer_g0.py tests/test_dory_attention_scratch_g0.py tests/test_dory_prefix_lifecycle_evidence.py tests/test_dory_prefix_retirement_contract.py tests/test_dory_prefix_retention_g0.py tests/test_dory_lifecycle_g0.py -q
66 passed, 116 subtests passed in 1.36s
```

Adverse cases include unqualified backend, tampered worker, missing paired
roles, PDL attributes despite env0, foreign stream, stale loaded-module hash,
wrong nonce/sequence, reused selector state, unknown/missing launch sites,
missing fault seam, injected real device fault, false success, retry,
failed-buffer read, nonzero preflight enqueue, void-free cleanup, live Job
members, unreleased files, wrong pair/clock, incomplete lease interval,
insufficient initialized payload, allocation-only evidence and foreign/desktop
interference. No failed test run occurred in this increment.

Private result: `Temp/opencode/dory-prefix-restore-preflight-v1/preflight.private.json`,
SHA `df7015dd0e08969430534f7a77e572841fe2c7dd6722ecabcbc9044c705af1a7`.
All18inputs rehash unchanged. Earlier offline audit failures, failed reference
timings and the consumed diagnostic claim remain intact.

## Decision / next discriminating work

Receipt semantics and default denial are CPU-qualified only. **Do not call
the native harness qualified, select G1 or launch a candidate.**
Next implement/seal the isolated native hook/build and checked cleanup seams,
then qualify their actual observations against this verifier before attempting
device admission. Do not substitute more positive JSON fixtures for that work.
Re-use the existing private Job controller only with scope-matched cleanup
evidence; do not import consumed release claims.

No candidate timing without valid independent controls; closed timing designs
remain closed. Transfer only fail-closed receipt requirements and counterexamples
through M18; recipient campaigns deferred. New qualified performance gains,
G2–G5 acceptance, real-workload latency/VRAM improvement, matched ceilings,
convergence and measured transfer savings remain unestablished.
