# EXP-NR4-FLOAT-CODES-G1-RUNNER-PREP-001

## Scope and disposition

CPU-only preparation following fixture publication `e7ca56fa`.
**Device correctness remains UNQUALIFIED; GPU admission remains HOLD.**
No model/weights/runtime/default/selector installation changes.

`c/tools/dory_nr4_g1_runner.py` implements identity-bound corpus orchestration,
response validation and complete-buffer comparison.
`c/tests/dory_nr4_g1_worker.cu` prepares the internal float-kernel device
routine. Its executable main **always refuses execution**, before explicit
CUDA calls. No executable is launched in this increment.

This is not a working authorized device campaign: integrating the physical
ownership/interval provider, process adapter, linking/encoded-kernel identity
and actual device execution remains future work. No unreviewed JSON grant,
environment token, idle snapshot or CPU-test flag unlocks the CLI.

## Identity and comparison gates

An identity description binds distinct macro0/reference and macro1/candidate
artifact paths/SHA-256, explicit modes, source paths/SHA-256, device and corpus
manifest SHA-256. The runner checks artifact/source/input identity before and
after each transport request. New internal-kernel workers do **not** inherit
the historical DLL's code identity.

Responses must match case/mode/macro/input/binary identity, requested budget,
runtime/template rows, live tails, grid/threads/device and explicit packed
float path. They must report checked launch status and synchronization.
Unsupported budgets or mismatched dispatch fail closed; rejected shapes must
have zero launches and no output.
Responses also require process exit0: native stdout is emitted before cleanup,
so its success record is provisional until the process completes successfully.

Comparisons require the **entire** expected output byte count, finite values
in both buffers and exact bytes, including signed zero. Matching NaN/Inf
buffers fail. A single mismatch stops before the next case; no averaging or
numerical tolerance can compensate. For finite bitwise-equal buffers absolute
error/RMSE are zero and top1 matches; zero-norm cosine stays null.

`compare_corpus(..., cpu_standin=True)` is a test seam for an explicitly
CPU-tagged adapter only; a CUDA-tagged identity still hits unconditional
admission denial. The CLI has no CPU-execution or GPU-bypass flag. Check-only
reads and validates files without loading/spawning the worker:

```text
python c/tools/dory_nr4_g1_runner.py --corpus <private-corpus> --identity <identity.json> --check-only
```

Identity files are not ownership credentials. A reviewed device adapter must
add independent code/compiler/lease/interval evidence, timeouts, exact process
cleanup and reporting before native execution can be wired.

## Prepared native routine

The translation unit requires an explicit isolated backend include path and
macro0/1. Main's unchanged CUDA header contains no candidate switch, so
compiling macro1 against main is **not** a valid candidate build.

The routine bounds-checks the fixture dimensions/stride/lengths before CUDA.
It rejects insufficient requested shared budgets without CUDA initialization.
For admissible geometry it prepares a fresh-process run with all three packed
float selectors explicitly set, a named device/stream, queried opt-in capacity,
and the **direct `bd_gemv_f_launch`** path—not public integer/MMQ/GEMM selection.
Output starts as a NaN sentinel; launch error, stream synchronization, output
finiteness/write and resource-cleanup failures invalidate the case.

Reported geometry is **host launch parameters**, not independent device trace
evidence. This proves neither public backend routing nor full-model parity.
Fresh processes avoid cached selector and attempted opt-in state.
The external prepared function is not connected to the executable main; no
callable device path is exposed by the Python CLI.

## Evidence and remaining gates

`nr4-g1-runner-tests.json` records CPU failure-injection and protocol tests.
The current combined run passes **24 tests/41 subtests**.
They cover all128 fixture responses with a deterministic callable stand-in,
not a CUDA implementation or golden numerical oracle; default/cuda-kind
admission denial, stale binary/input/manifest, incorrect dispatch/identity,
missing synchronization, partial/nonfinite/signed-zero/tail mismatch, and
stop-on-first-failure are exercised.
An actual Python `-O` check-only subprocess also passes and rejects a forged
preparation scope: the runner's integrity/admission checks do not depend on
Python `assert` statements.

Offline object compilation, when recorded in `nr4-g1-worker-compile.json`,
checks the prepared routine against the checksum-matched isolated header in
both modes, with strict SM120 build flags. An object is not a linked or
executed runner, nor allocated-code identity for a future executable.
The initial shell wrapper quoting failure occurred before compiler launch;
it is a preparation failure, not a kernel or correctness regression.

Both strict SM120 object builds passed (macro0/1, exit0, empty stderr,
117.96/121.56 CPU build seconds). The checksum-matched isolated header was
used. Neither object was linked, loaded or executed.
Independent source review found no preparation-blocking issue, but confirmed
that the exported dormant routine itself is not an authorization boundary
and that native-report adaptation is still missing. It must never be exposed
through a loader without provider-backed admission.

NO_CHANGE remains installed. Next: reviewed provider/process/identity
integration, then owner-authorized device G1, then full-model parity before
separate G2. Existing timing/latency/ceiling/transfer-cost gaps remain open.
