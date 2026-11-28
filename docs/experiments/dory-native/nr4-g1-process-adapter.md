# EXP-NR4-FLOAT-CODES-PROCESS-PREP-001

## Outcome and boundaries

CPU process preparation after `3e86781a`: **37 tests/57 subtests pass**.
Real CPU-only Python children exercise the native-shaped request/report
protocol, exit validation, private Windows Job containment and failure paths.
Four contained read-only cuobjdump processes re-extract the existing macro0/1
DLLs and reproduce all four expected kernel encodings/resources per mode.

**Not a device G1 pass, linked-worker qualification or installation.**
No native worker was linked, loaded or executed; GPU HOLD is unchanged.
Native main still refuses execution. The device process entry/parser and
qualified owner/interval provider remain unwired. Original weights, required
precision, reference/rollback, runtime and public APIs are untouched.

## Process adapter

`c/tools/dory_nr4_g1_process.py` prepares the fresh-process command layout
and maps flat native launch fields to the runner response envelope.
Currently only explicitly CPU-tagged Python stand-ins can execute. A CUDA
identity hits `admit_gpu()` before process creation even with the CPU flag.

Private bootstrap waits on stdin until its kill-on-close Windows Job is
assigned. The nonce is **a start fence, not authorization**. Job creation/
assignment uses explicit HANDLE signatures; cleanup reuses the qualified
`dory_boundary_controller.terminate_job` primitive.
No process-name scans, broad taskkill, installed model restart or user process
termination occurs. Child commands and inputs use resolved absolute paths.
Both bootstrap and nested process suppress console creation.

Parent checks worker/interpreter/adapter/input identities; explicit float
selectors are set in the child's environment. Host NR/template/shared/grid
fields come from the report, not the expected geometry. Tail counts are
derived from **reported** NR and validated against the fixture.
Device identity missing from the old native report is parent-bound request
metadata, not independently observed device execution.

Success requires process exit0, no surviving Job members, verified Job
termination/closure, correct report, exact output length and unchanged
artifacts/inputs. Native stdout success before cleanup is provisional.
The runner now explicitly requires `cleanup_verified=True`.
Nonfinite buffers remain rejected by complete-buffer comparison.

Deadline/log/output limits are checked roughly every25ms, with file-backed
logs avoiding unbounded pipe capture. These are **sampled fail-closed limits,
not strict disk quotas**. Cleanup is bounded separately (existing Job helper
up to10s); Windows exit accounting gets at most0.5s to drain after process
exit. A lingering descendant still invalidates success even if cleanup kills
it successfully.

## Linked-image checks and extraction boundary

`c/tools/dory_nr4_g1_linked.py` provides:

- structural PE32+/AMD64 executable checks, excluding DLLs/objects and
  out-of-bounds/unbacked entry sections; not a full Windows-loader validator;
- explicit SM120 SASS encoding and register/stack/shared/local resource
  comparison for all four NR1/NR4 packed113/114 kernels and all emitted copies;
- receipt/artifact/dump/mode/baseline integrity checks;
- independent `recheck_linked_identity` using fresh read-only extraction.

**A saved receipt alone is not PE-to-SASS provenance or worker attestation.**
The receipt checker deliberately documents that narrower scope. A future
device admission path must cross the trusted fresh-extraction boundary and
bind worker/header/backend/compiler/flags plus the final linked executable.
Current GPU admission remains unconditional HOLD regardless of receipts.

Only checksum-qualified cuobjdump/nvdisasm from the earlier compiler audit
can enter extraction. Their canonical filenames and bytes are checked,
copied into a fresh private tool directory and placed ahead of System32
with no other PATH entries. This constrains helper resolution; it does not
claim an independently traced nvdisasm invocation. Tool/input hashes are
rechecked after extraction. The named worker is always a **read-only input**,
never the process image. Extraction itself uses the same nonce-before-Job
containment pattern with file-backed output and sampled size/deadline checks.

## Evidence and adverse cases

- `nr4-g1-process-tests.json`:37 tests/57 subtests including real process pair,
  dispatch rejection without output, malformed JSON, partial output, log
  flood, nonzero exit despite success stdout, nonfinite bytes, timeout,
  literal worker→child→grandchild cleanup and surviving intermediate/
  descendant rejection. Assignment failure never releases the target.
- Cleanup-error injection invalidates success after actual cleanup. It does
  not qualify every kernel-level termination/query/handle-close failure.
- Linked unit tests use synthetic PE/protocol data and explicitly mock the
  dump parser for receipt-metadata tests. Encoding/resource parsing has
  separate positive and negative tests. These are not genuine linked-worker
  attestations.
- `nr4-g1-offline-process-smoke.json`: actual contained read-only re-extraction
  of the existing two DLLs matches the compile-G0 encodings/resources;
  each DLL is hash-bound before/after and all Job members are cleaned up.
  This tests the new extraction process, not another scientific trial or
  a linked executable.

Initial CPU process tests had two false failures because Job accounting
lagged process exit. A bounded drain and hidden nested process launch fixed
the lifecycle; the corrected suite passes. No device regression is inferred.
Independent review identified the receipt-provenance boundary, helper
resolution, output-memory capture and relative-path concerns; fixes/scoped
claims above address them without granting GPU execution.

## Next discriminator

Retain NO_CHANGE. CPU work can next prepare the native request entry and
offline-linked macro0/1 executables while preserving HOLD, then independently
re-extract and bind final linked code. Device G1 still requires an authorized
exclusive owner plus qualified physical interval evidence/provider integration.
No timing, full-model parity, convergence or measured transfer savings are
claimed here. Recipients may reuse this process/identity recipe conditionally
on platform, ABI and their actual dispatch; recipient campaigns remain deferred.
