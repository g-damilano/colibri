# EXP-PREFIX-RESTORE-NATIVE-HOOKS-001 — sealed source, CPU seams only

Baseline `472f72077d02af2d19daa72efa5e3cc72f76887d`; E148/M18.
Requirements R1/R3/R4/R6/R9.

**Native hook source and isolated backend overlays implemented/sealed.
The exact hook header passes108CPU fake-API assertions. The CUDA overlays
have NOT been compiled or executed; native harness qualification and device
admission remain HOLD.** NO_CHANGE remains installed. No candidate timing.

## Concrete implementation

`c/tests/dory_restore_native_hooks.h` is compile-gated by
`DORY_RESTORE_NATIVE_HOOKS`; accidental production inclusion fails compilation.
It supplies:

- A bounded callback event sink with hex nonce and reference/candidate role
  validation. Bad sink, overflow, launch error or changed stream latches failure.
- Pre-launch refusal unless PDL is explicitly0 and the nonlegacy stream matches
  the owned hook instance. The private CUDA wrapper uses ordinary `<<<>>>`
  directly; it never calls the PDL extended-launch API.
- Seven exact launch-site names: scores,fused,softmax,values and the three
  copy kernels. Other launch names are not presented as those seven sites.
- Eight single-use status-only seams: preflight,hidden,K/V span1,K/V span2,
  submit,completion. Armed failure skips the callback and latches refusal;
  a failed instance cannot retry through the status facade.
- Checked cleanup: set device→synchronize→release, short-circuit on failure.
  No release after failed device selection or failed synchronization.
  Release acknowledgements occur only after a successful release callback.
  Failure remains latched even if later cleanup succeeds.

`c/tools/dory_restore_hooks_build.py::overlays` derives two private source
files from the unchanged production sources:

1. `backend_gpu_compat.h`: hard ordinary-stream launch route with required
   installed hooks. A refusal or failed launch/event sink aborts the private
   process rather than silently returning apparent backend success.
2. `cuda_chain.cu`: seven site-specific launch wrappers, isolated hook-start
   export and checked `cc_free` instrumentation. It checks device selection,
   compute/copy stream synchronization and cudaFree/cudaFreeHost status.
   Uncertain cleanup retains metadata/quarantines context and emits no success
   acknowledgement. No device-byte decrement on uncertain release.

Only these copies under `Temp/opencode/dory-restore-native-hooks-v1/` are
modified. Repository production headers, installed runtime/reference, weights,
driver, rendering and user temporary work remain unchanged. Kernel arithmetic
and checkpoint storage/copy policy are not modified.

The start export installs one immutable hook instance per instrumented module.
It must run before any instrumented call and is not a native harness entry
point. Full controller/module ownership, paired-role scheduling and shutdown
are still integration work; do not silently enlarge the four-start sealed
plan to fit a new arrangement.

## CPU execution and seal

`c/tests/dory_restore_native_hooks_cpu.cpp` includes the exact hook header.
One private compiler Job and one CPU worker Job ran using the retained Winlibs
C++ compiler; all source/compiler bytes are bound in the receipt. Fake API
callbacks have no CUDA implementation, no weights and no device query.

Observed:

```
CPU_checks: 108
CPU_launch_events: 14 (7 each reference/candidate)
injected_status_seams: 8
cleanup_failure_stages: 3
native_CUDA_compiled: false
native_CUDA_executed: false
GPU_runs/timing_runs: 0/0
live_release_available: false
```

Checks cover all seven sites/both roles, no callback after injection,
no retry, cleanup after injected failure retaining the latch, short-circuit
at set-device/synchronize/release errors, PDL1/null/foreign stream refusal,
launch error, bad sink, malformed nonce and unknown role.

Private sealed overlay SHA256:

- compat: `a7c18970e034fcd6f520ee76c2f3cdc87d305e58d3a2ea889fefc570d78796dd`
- chain: `7563df9c1f3713a51d793356238f7ebeaabdbdbfd8106e80ad8a55d7132d9ffd`
- hook header: `47bc946c8cb266afa1fae4ce0236620fecfc717b1efbc7cbbbeef5161bd671c9`
- CPU worker: `169aface386d58462434380e1f9cddec78ce7674c62e0a6caf73641e92d06253`
- raw CPU output: `54b49c6ef87253384034d4f8c6bd0b28a2b02f44b0b791315c9784ffe9b4da93`

Build receipt: `Temp/opencode/dory-restore-native-hooks-v1/build.private.json`,
SHA `8fea9f5b8626fe64eb5f78af1edc6ac1ecc7ba85ab5250cde8a718c4bdd7049a`.
Generated CUDA text is sealed but not CUDA-syntax/build qualification.

```
python -m pytest tests/test_dory_restore_hooks_build.py -q
2 passed in 0.14s
```

Combined regression, new suite plus all ten E147 suites:
**68 passed,116subtests passed in1.44s**. No failed build/test in this
increment. Previous negative receipts and consumed claims remain unchanged.

## Integration gates discovered, not relaxed

- **Artifact identity:** instrumentation necessarily changes the backend image.
  E147's original qualified-DLL pin correctly rejects an instrumented image.
  Do not substitute a new hash or claim pairing qualified. A reviewed
  instrumentation-only backend build and a separately sealed paired reference
  design are needed before any admission change.
- **Receipt provenance:** raw native-header launch events are not complete E147
  receipts. They lack actual loaded-module/init observations and a trusted
  controller envelope. Preserve per-instance native sequence numbers and
  correlate them with controller/process identity; do not fabricate init events
  from environment strings or rewrite native observations into “proof.”
- **Fault wiring:** eight status seams are implemented and CPU-exercised.
  They still need connection at the exact real restore/submit/completion call
  boundaries in the isolated worker. They are not evidence of real CUDA faults.
- **Cleanup:** callbacks really return statuses in this implementation, unlike
  void-free inference; CPU success is still not actual CUDA release. Worker
  allocation accounting, latched hook checks, private Job/file cleanup and
  pending-buffer lifetime proof remain required. Retained unknown metadata is
  quarantine, not reclamation or successful cleanup.
- **Build/admission:** the new full backend and full/selective workers have not
  been compiled, loaded or admitted. No initialized-pair lease/provider receipt
  exists for them. E146 stays disabled and G1 unselected.

Next compile/inspect the isolated instrumentation-only build and qualify the
native controller envelope/ownership against a reviewed artifact seal before
attempting device admission. First keep paired-reference, process-budget and
fault wiring semantics explicit; do not bypass them to get a GPU result.
Do not repeat interval checks as a substitute for native integration.

No independent controls were repaired or retried; candidate timing remains
forbidden without valid scope-matched controls. Transfer only instrumentation
design/exclusions through M18, not native correctness or gains. Recipient
campaigns deferred. New qualified performance gains, actual-workload
latency/VRAM savings, convergence and measured transfer savings remain unproven.
