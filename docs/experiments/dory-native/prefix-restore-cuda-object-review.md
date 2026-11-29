# EXP-PREFIX-RESTORE-CUDA-OBJECT-001 — failed build gate; diagnostic code parity

Baseline `983ddf4824f3837af3f7500999c40bb3dd60c261`; E149/M18.
Requirements R1/R3/R4/R6/R9.

**The isolated CUDA compile attempt produced an object; its process gate
failed. Offline inspection finds all seven selected device-kernel encodings
identical to the qualified image. This does NOT qualify the build, a linked
backend, the native harness, artifact pairing or device admission.**
NO_CHANGE retained. No backend load, CUDA device execution, serving request
or timing; G1 remains unselected.

## Artifact/controller review before execution

E148's instrumentation-only backend must be shared by both full-restore
reference and selective roles in any proposed paired design. Only the host
copy-selection helper may later differ. The new backend identity cannot pass
E147's old-DLL pin. Do not replace that pin on the strength of this object.
Review/seal a new instrumented reference and prove instrumentation does not
weaken the oracle before admitting a new pairing.

A concrete controller conflict is now explicit:

- E148's hook-start export installs one immutable role/instance per module.
- Four fixed copy-kernel/fused-attention settings require fresh selector state.
- Separate reference/candidate role workers would therefore need **eight**
  starts, exceeding E146's sealed four-start cap.

The test records this conflict for that specific separate-worker design,
not a theorem that every possible controller needs eight processes. Do not
launch an under-covered four-worker campaign or silently increase the cap.
A reviewed controller design fitting four starts, or a separately reviewed
prospective plan revision, is required before execution. Neither is approved
here. Raw hook records also still need trusted loaded-module/init/controller
envelopes and real fault wiring; source callbacks are not observed native
launch/completion receipts.

## Concrete compile discriminator

`c/tools/dory_restore_cuda_compile.py` builds a flat, self-contained local
include closure from E148's exact private overlays and unchanged headers.
It verifies the sealed overlay/header hashes before a compiler starts.
The isolated source contains no selective-restore implementation.

The attempted command is **object-only**, not a DLL link:

```
nvcc --use-local-env -O3 -std=c++17 -ftz=false -arch=sm_120
  -Werror all-warnings -Xcompiler=/W3,/WX,/MD
  -DCOLI_CUDA_BUILDING_DLL -DDORY_RESTORE_NATIVE_HOOKS=1
  --keep --keep-dir PRIVATE_KEEP -c PRIVATE_SOURCE/cuda_chain.cu
  -o PRIVATE/cuda_chain_hooks.obj
```

MSVC setup/tool entry points and source inputs are hash-bound. Ambient NVCC,
CL and LINK flag overrides are removed. This is not a complete hermetic
Windows SDK/toolchain qualification receipt. The object was never linked or
loaded; no exported hook was invoked against CUDA.

## Preserved failures, in order

1. **Staging v1:** writing the copied hook header as text changed LF→CRLF;
   the exact E148 header hash gate rejected it before compilation. Both
   generated overlay hashes matched. Correction copies that sealed header
   as bytes; a regression test covers it. Source directory/failure receipt
   remain in `Temp/opencode/dory-restore-cuda-object-v1/`.
   Receipt SHA:
   `df0408ae15d55b4c6c0c108d6aa142397db8c617e83a93ffc37ad5291e3183aa`.
2. **Compile v2:** source seals passed and an object was produced, but the
   inherited private Job runner rejected `CPU preparation exit/descendant
   cleanup`. The compile stdout contains the source and generated host-file
   names; stderr is empty. The runner combines child exit and residual Job
   activity in one predicate, so this receipt **does not distinguish** a
   nonzero exit from remaining owned descendants. Do not invent a telemetry,
   compiler or scheduling cause. Preserve the failure and diagnose those
   counters separately before a new build attempt.
   Receipt `.../dory-restore-cuda-object-v2/compile.private.json`,
   SHA `038e620a4b7fa3cd9fe0e63c2d784fab55f700cd7074ab1c0eed062705137253`.
3. **Inspection v1:** full object PTX dumping exceeded the existing8MiB log
   bound; the owned job was stopped. No log cap was enlarged. Failure receipt
   `.../dory-restore-cuda-object-inspection-v1/failure.private.json`.
   Subsequent inspection requests only seven named SASS functions.

These are source/tool/process failures, not failed performance measurements.
No noisy timing design or consumed claim was retried.

## Bounded diagnostic result

`c/tools/dory_restore_cuda_failed_inspect.py` accepts only the exact failed
receipt/object, checks its source snapshot and inputs, then disassembles seven
named functions with the qualified offline tools. It refuses to upgrade a
failed build regardless of encoding equality.

Object bytes11133452; SHA
`32f25e3497426a44fa81471a9407f21b188249837597883728868dec8ce2884b`.
Selected SASS SHA
`1a523ab469f72941a9d774334de755178bc9aefb6656dc5fdc5a600acce218b1`.

| Function | Full instruction encoding equals E145 qualified image |
|---|---|
|dory_scores_kernel|yes|
|dory_attention_fused_kernel|yes|
|dory_softmax_kernel|yes|
|dory_values_kernel|yes|
|cc_copy_k|yes|
|cc_regions_k|yes|
|cc_copy_grid_k|yes|

Each selected object function has one complete contiguous instruction slice.
This supports static device-code preservation for those functions only:
not whole-object/DLL identity, host hook execution, actual ordinary launches,
memory visibility, error-path cleanup or numerical inference parity.
The full PTX dump remains unqualified and is not used as a passing receipt.

Successful **diagnostic**, not build acceptance:
`Temp/opencode/dory-restore-cuda-object-inspection-v2/inspection.private.json`,
SHA `564a309b29c7ffb07effeb8b0ba0906d02a4e4ff00a50834a2a600fb2dd52d9c`.

```
build_gate_passed: false
all_seven_device_encodings_equal: true
native_build_qualified: false
native_backend_linked: false
G1_selected: false
live_release_available: false
```

## Verification and revised queue

From `c/`, combined E148 suites plus
`tests/test_dory_restore_cuda_compile.py` and
`tests/test_dory_restore_cuda_failed_inspect.py`:
**73 passed,116subtests passed in1.67s**.

New tests cover private include closure, object-only strict flags, exact
header byte staging, inability to compensate failed build gates with matching
code, and the separate-role worker-budget conflict.

Next diagnostic must capture compiler exit code and residual owned-Job counts
separately, retaining strict cleanup. Do not rerun the compiler without that
discriminating recorder change. In parallel conceptually (not new agent work),
resolve instrumented reference/pairing/controller budget design before linking
or selecting a native correctness run. Hooks/faults/checked releases must still
be observed with trusted provenance; initialized-pair device admission remains
absent. No actual GPU run is queued by this result.

Transfer E149's failed-build non-upgrade rule, exact-byte staging and controller
budget exclusion through M18, not native correctness or performance. Recipients
deferred. No new qualified gain, G2–G5 acceptance, actual latency/VRAM result,
matched ceiling, convergence or measured transfer saving.
