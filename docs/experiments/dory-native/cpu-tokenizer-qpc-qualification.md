# EXP-CPU-TOKENIZE-QPC-001 — recorder/protocol CPU qualification

Baseline: `8a897bed8d88552f932691b9a63cd1bdaded5e9f`.
Requirements R1 preservation, R2 component attribution, R3 bounded controls,
R4 identity/reference, R6 deferred recipients, R9 incomplete closure.
Evidence E115/E116; mechanism M15.

**Recorder/protocol tests pass. No actual reference measurements, candidate
timings, model inference or GPU runs. NO_CHANGE remains installed.**

## Hypothesis and scope

Prediction: a bounded reference-only native recorder can replay the existing
control plan and reject clock, parity, accounting, noise, identity and owned
process failures without releasing a subsequent worker.
This is an instrumentation discriminator, not a speedup experiment.

Added `c/tests/dory_tokenizer_qpc.c` and `dory_tokenizer_qpc.h`: actual
`tok_encode`, preallocated caller output, eight warmup encodes and eight
four-batch quartets, 64 encodes/batch. Native frequency and 1025 calibration
reads must be positive/monotonic, with observed minimum positive tick <=1us.
Later QPC reads remain monotonic; a failure latches the clock invalid.
The 39s native deadline leaves margin inside the unchanged 40s parent bound.

QPC spans include the encode loop, call/return, loop and count accumulation.
They exclude vocabulary loading, rendering, file IO, caller allocation,
full-vector comparison and log writes. Internal allocations in `tok_encode`
remain included. Counts accumulate across all 64 calls; complete IDs and
sentinels are checked after each batch (not independently after every call).
No whole-request, HTTP, TTFT or installed-binary equivalence is claimed.

The adapter `c/tools/dory_tokenizer_qpc.py` revalidates:

- Canonical control-plan SHA `fd8d92df…`, raw preparation SHA `e5775e2b…`,
  all 34 prior files, exact short/long rendered bytes and complete frozen IDs.
- Fixed native build command and source dependencies, compiler, PE64 image,
  actual QPC imports, adapter/Job helpers/interpreter, four exact schedules.
  PE import inspection is necessary, not proof of source equivalence alone;
  the separately retained build receipt binds the generated image to inputs.
- Nonce before Job-contained child release, per-worker/campaign limits,
  exit/stderr/descendant cleanup, sampled output caps and file release.
- Raw ticks, count/order/epoch/orientation, integer fields, complete-ID/guard
  claims and recomputed RR maximum/median/drift. First hard failure or
  reference-noise stop prevents later workers. No retry or outlier removal.

The original control plan remains unchanged/disabled as historical evidence.
`run(..., authorized=False)` rejects before identity access; calling the
reference runner requires explicit release. Even successful reference controls
keep `candidate_timing_allowed=false` and `performance_qualified=false`.
No candidate branch, cache implementation, backend/model load or CUDA linkage.

## CPU evidence

From `c/`:

```
python -m pytest tests/test_dory_tokenizer_qpc.py tests/test_dory_tokenizer_baseline.py tests/test_dory_nr4_g1_process.py tests/test_dory_serving_boundary.py -q
44 passed, 111 subtests passed in 11.08s
```

Native tests compile the **actual recorder source** with a test-only synthetic
QPC and deterministic encoder stub. All four schedules replay frozen complete
22/1047-ID vectors. No real QPC tokenizer measurement is taken by these tests.
Cases include zero/backward/coarse/stuck clock, too-short/long batch, elapsed
deadline, warmup/batch ID or count corruption, guard overwrite, maximum RR,
median RR and epoch drift, unknown worker/switch, malformed accounting,
noninteger counters, fake boolean, reordered/missing records and false stops.

Actual Windows Job tests drive that synthetic executable through the same
adapter/bootstrap: successful release, timeout, failed assignment before
release, schedule drift before child validation and an exiting intermediate
that leaves an owned descendant. Failure must invalidate the run; owned Job
termination and released logs are checked. Existing shared-helper adversarial
tests and unchanged serving-boundary tests pass in the same command.
Simulated campaigns stop on first/middle/final failure, noise or deadline and
retain invalid receipts. Stub PEs without actual QPC imports are refused by
the real-image identity validator. Frozen files/build/plan/source failures
are denied offline, without recorder invocation.

The real CPU worker was built using the same qualified GCC16.2.0 compiler and
six fixed baseline flags, `-lm`, sanitized environment and bounded compiler Job.
It was **not executed**. Offline import inspection found
`QueryPerformanceCounter` and `QueryPerformanceFrequency`, no CUDA DLL.
Final executable SHA:
`cf887d6a13845906b35958f7dafec23f71ae06941fb4e7c3013f2fe4136bc04a`.
Final identity binds 48 files; see the public JSON for all seal hashes.

## Chronology, limits and next decision

Retain development failures, not performance failures:

1. Initial pytest collection found a Python indentation error; corrected.
2. An adversarial test assumed workers 1/2 had different schedule bytes;
   the sealed schedules were equal. The test was corrected to mutate actual
   bytes, without changing the plan or making a timing retry.
3. The first offline image predates sticky clock invalidation/build-provenance
   hardening. It remains in private `dory-cpu-tokenizer-qpc-worker-v1`, unused.
   The final v2 build and identity are retained separately. No real worker
   execution occurred in either version.

This supports CPU recorder/control-path feasibility, not runtime clock/noise
qualification. Native timer instrumentation has loop/QPC overhead; synthetic
tests cannot establish its fraction of true encode cost or desktop stability.
Output bounds are sampled, not storage quotas; Job cleanup has bounded drain
and termination overhead, not a hard real-time campaign completion guarantee.
Digest checks fence release but do not provide an OS-level immutable-file lock.

Next minimum discriminator: a single separately recorded reference-only
campaign against this 48-file seal and unchanged plan (short,long,long,short;
8224 maximum encodes, four workers, 180s release budget). No warmup search,
threshold changes or silent retries. Any invalid clock/timer/noise/identity/
cleanup result stops later workers and defers interpretation.

The 2ms usefulness rule still applies only to tested histories after valid
independent reference controls. Actual repeat eligibility, tokenizer cost,
Amdahl fraction and cache value remain unknown. No NR4 noise reopening,
integration/promotion, recipient campaign or upstream PR. Full-model/default
performance, real-workload latency/VRAM, matched ceilings, convergence and
measured transfer savings remain unestablished.
