# EXP-RESTORE-SEALED-COMPILE-001 — compiler0, residual Job gate fails

Baseline `cbae77ff35380f4a2178a036185c1abd2105fd6d`; E151/M18.
Requirements R1/R3/R4/R6/R9.

**Sealed compile-only adapter implemented and used for one isolated object
attempt. NVCC, command wrapper and bootstrap all returned0; the owned Job
still reported1member after the fixed grace. Build-process acceptance FAILS.**
No linked backend/native G1, device admission, CUDA execution or timing.
NO_CHANGE remains installed.

## Adapter and sealed command

`c/tools/dory_restore_sealed_compile.py` adapts E150's nonce-fenced,
private-Job process recording to the exact E148 instrumentation source.
The historical E149 source snapshot/tool pins are verified unchanged.
Forty-eight bindings cover selected sources/tests/helpers, staged headers,
tool entry points, prior receipts and generated batch script.

Before executing a command, parent and fenced bootstrap validate:

- Exact adapter/interpreter identities and historical source/tool seals.
- All staged source bytes, including the byte-preserved E148 hook header.
- The reconstructed strict `build.command`: NVCC SM120,O3,C++17,ftz=false,
  warnings-as-errors, explicit hook opt-in, **`-c` object-only**.
- Exact batch content and fixed cmd.exe invocation; no caller-supplied
  arbitrary executable, link command or CUDA worker is accepted.
- A fresh private output directory and all declared file hashes.

Ambient NVCC/CL/LINK overrides are removed as in the previous attempt.
The batch captures NVCC `%ERRORLEVEL%` immediately, writes an exit marker,
then returns that status. The bootstrap separately records the command
wrapper exit and compiler marker before returning its own0. Parent validates
nonce/PID, samples owned-Job counts and rechecks the exit marker after cleanup.

This is a sealed command/source/tool-entrypoint record, not a claim of a
hermetic Windows SDK or complete compiler provenance qualification.
It does not change E146, E147's artifact pins, the native role router or the
installed runtime. An object may be produced even while acceptance remains
false; object existence is not used to override any exit/cleanup gate.

## Actual single-attempt result

Private directory: `Temp/opencode/dory-restore-sealed-compile-v1/`.

| Field | Observation |
|---|---:|
|NVCC compiler exit marker|0|
|Command-wrapper leaf exit|0|
|Bootstrap exit|0|
|Owned Job active at bootstrap exit|2|
|Owned Job active after unchanged0.5second grace|1|
|Timeout|false|
|Forced cleanup of owned Job|true|
|Verified cleanup / file release|true /true|
|Compiler marker independently rechecked|0,agrees with leaf receipt|
|Logs bounded /stderr empty|true /true|
|Input bindings unchanged|true|
|Build-process acceptance|**false**|

The reused termination helper verifies Job count0 before closing the private
handle; only that Job is terminated. No unowned process, display, driver or
installed serving process was touched.

For **this attempt**, the failed predicate is residual owned-Job accounting,
not a nonzero compiler/wrapper/bootstrap return. The retained member's identity
and reason are UNKNOWN. No telemetry, conhost, driver, scheduler or frequency
cause is inferred. The earlier E149 attempt remains independently ambiguous;
this new result does not rewrite its missing observations.

Strict cleanup is preserved. Do not lengthen grace until success, waive
residual members because termination worked, or use the object to compensate.
No further compiler attempt was made.

Object SHA:
`a02b66d1f0a29adb14147ff3f777c167de0d8ee2cc0430677943e8a9bc5d8c91`.
Receipt `compile.private.json` SHA:
`7e1b1402216f1123a381c4898d846abac9b2dc135c5221063b0d8dd4b7f2cabf`.
Marker, nonce start packet, leaf receipt and stdout/stderr remain beside it.
The new object was not loaded, linked or promoted. E149's seven encoding
matches remain evidence for its own object, not an inspection claim for this
new object.

## Verification

From `c/`:

```
python -m pytest tests/test_dory_restore_sealed_compile.py -q
4 passed, 12 subtests passed in 0.17s
```

Combined E150 suites plus the new sealed adapter:
**80 passed,135subtests passed in1.90s**.

Tests cover exit-marker ordering, shell metacharacter rejection, compiler
exit as an independent hard gate, nonzero wrapper/bootstrap/residual Job,
missing/timed-out statuses, failed cleanup/file release, missing/corrupt
markers and default-denied execution. The actual child also revalidated the
full command/source seal before the observed compile.

No failed unit test in this increment. The **actual build-process result is
negative**, preserved with `passed:false`; unit-test success does not turn
that receipt into a passing build. Earlier compile/staging/log-bound failures,
failed timing receipts and the consumed diagnostic claim remain unchanged.

## Decision and minimum next discriminator

The requested independent exit/Job discriminator is now exercised on a real
compile. It has narrowed the **current** failure to residual owned-Job
accounting while retaining strict refusal.

Before another compiler attempt, qualify an owned-Job identity collector on
CPU fixtures: query only this Job's process list, verify membership and process
generation before obtaining executable identity, and record observations before
termination. Do not enumerate or terminate unrelated device/desktop processes.
Do not guess the member from a count or reuse a potentially recycled PID.
Only decision-relevant identity evidence may motivate a targeted controller
repair; no blanket cleanup waiver or environment sweep.

The disabled four-worker paired-entry proposal still needs a qualified native
router and reviewed common-image artifact identity contract. Instrumented
reference/harness pairing, observed launch/fault/release provenance and
initialized-pair device admission remain unqualified. G1 stays unselected.

No candidate timing without valid independent controls; closed designs remain
closed. Transfer only the sealed-adapter/noncompensatory exit-Job lesson,
not native correctness or gains; recipients deferred. New qualified performance
gains, G2–G5 acceptance, real-workload latency/VRAM improvements, ceilings,
convergence and measured transfer savings remain unproven.
