# EXP-CPU-TOKENIZE-LIVE-CONTROLLER-001 — default-deny release control

Baseline: `f8e092fbbf5ebd9beb0edda09804fb53d173fc28`.
Requirements R1 preservation, R3 bounded independent diagnostic,
R4 identity/reference, R6 deferred recipients, R9 incomplete closure.
Evidence E130/E131; M15.

**Controller CPU qualification passes. Real diagnostic NOT released, real
dual-counter image remains unexecuted. No tokenizer timings, GPU/model run,
control retry, candidate timing or production change.**

## Minimum change and release contract

Added `c/tools/dory_tokenizer_live_controller.py`; the previously sealed
recorder, adapter, proposal, G1 candidate and production source are unchanged.

The only live campaign entry is `run(..., authorized=False)`. Exact boolean
`True` is required before any artifact read, claim, output creation or spawn.
Explicit release is separate from CPU qualification and cannot be inferred
from a passing test. This increment never calls the real live entry.

Before a release, the controller:

- Pins the55-file identity SHA `313dbbae…`, checks every file, original48-file
  inclusion, exact reference image `df8ea0df…`, build receipt `a17c5ee2…`,
  compiler/flags/source command, actual counter imports and G1 receipt.
- Preserves the immutable historical disabled flags in that identity and
  proposal SHA `113e94c2…`. A new explicit release would be recorded out of
  band, not rewrite old evidence or implicitly enable candidate timing.
- Verifies the published CPU qualification receipt and the exact current
  controller/test/fixture source hashes. These five source bindings overlay
  the55-file native seal; they do not replace or silently reseal it.
- Derives the campaign claim from the **bound build directory**, not the
  caller's output directory or a copied identity path. Atomic exclusive
  creation permits only one release attempt. A claim is never deleted,
  reset or retried by this code, even when zero workers start.

Once claimed, only a new owned output directory is used. Each worker gets the
exact reference-only command and frozen bytes/IDs for the sealed order
long,short,short,long. No executable, input, workload or threshold override
is accepted.

## Fail-stop, ownership and retention

The controller enforces the unchanged ceilings:4worker attempts,
2080maximum encodes,15s/worker,75s campaign and56s measured spans. Native14s
self-deadline and all 2%/1%/5% gates remain in the sealed worker/model.
Parent deadlines include identity work, child startup, execution and cleanup
within the campaign release window. Cleanup may incur bounded termination
overhead; this is not a hard real-time completion guarantee.

Before nonce release and in the child, revalidate pinned identity,
qualified controller sources, exact command/input hashes, canonical claim,
current receipt, expected worker ordinal and pending-release state.
The child additionally creates an atomic **per-worker native-start claim**
before invoking the encoder image. Duplicate packets, stale/post-failure
receipts, wrong output ownership or out-of-order workers cannot restart it.
Historical old adapters remain disabled.

The Job wrapper assigns the waiting Python child before releasing its nonce,
bounds file-backed logs, requires exit zero/empty stderr/zero active owned
descendants, terminates only the owned Job and verifies file release.
Input/source identity is checked again after return. No unowned process is
stopped. File hashes are fences, not OS-level immutable locks or protection
against a malicious actor with workspace/claim write privileges.

Receipt checkpoints use exclusive temporary files plus atomic replacement
inside the newly owned directory. Persist attempts before dispatch and raw
rows before interpretation. Any identity, counter, clock, ID, guard, timer,
noise, cleanup, parse, budget or receipt failure cancels later workers.
The claim remains consumed on errors. If directory/receipt IO itself fails,
the claim retains the attempted output/source scope; a complete result receipt
may be unavailable. No retry fills that gap.

Receipts distinguish worker **attempts** and attempted encode ceilings from
confirmed work. A missing footer is not zero executed work. All completed
worker records must satisfy the sealed decoder; invalid raw files remain
private. Even four completed diagnostic blocks produce
`DIAGNOSTIC_COMPLETE_NOT_G2`, with `reference_controls_qualified=false`,
`candidate_timing_allowed=false` and `performance_qualified=false`.

## CPU qualification evidence

From `c/`:

```
python -m pytest tests/test_dory_tokenizer_live_controller.py tests/test_dory_tokenizer_dual_counter.py tests/test_dory_tokenizer_cycle_proposal.py tests/test_dory_tokenizer_selector_g1.py tests/test_dory_tokenizer_match_model.py tests/test_dory_tokenizer_baseline.py tests/test_dory_serving_boundary.py -q
54 passed, 159 subtests passed in 9.60s
```

New tests verify:

- Default/nonboolean authorization denies without reads or dispatch; pinned
  identity/build/import/input commands; copying the seal cannot relocate the
  canonical claim.
- Synthetic successful/noisy campaigns, first/middle/final worker errors,
  pre/post-release deadline and identity/source drift, malformed footer and
  receipt IO failure. Later workers are cancelled; repeated attempts under
  another output name fail without dispatch or output creation.
- Pending-release state, ordinal/history checks and per-worker native-start
  claims prevent duplicate/stale/post-failure release. Real-image subprocess
  calls in these state tests are **mocked**, never executed.
- The **new live Job body and child bootstrap** are exercised using the
  already qualified synthetic counter/encoder image: success, timeout,
  surviving descendant, bad exit, malformed JSON, log overflow, failed Job
  assignment, drift after assignment and cleanup failure. The qualification
  branch requires a source-bound synthetic manifest and refuses a real build
  receipt before spawning. This branch cannot release the real clock image.

Native qualification uses fake counters and stub IDs, not QPC/thread-cycle
measurements or actual encoder timing. Temporary claims/output paths in tests
are separate from the canonical real claim. Earlier instrumentation/G1 tests
replay retained artifacts. There were no failed test runs or performance
trials in this increment.

After testing, offline verification confirms:

```
PASS pinned55file seal/import/build/old48inclusion/closedcommands
canonical real claim absent
real image unexecuted;0live measurements/GPU
```

The previous negative receipt remains
`2399039c26068e5b0806284097c58d1b61df77c2bbe729331b0b77de8d5cae74`.
Actual counter behavior, query cost and desktop stability remain unqualified.

## Decision and next minimum action

The default-deny live controller is CPU-qualified in this scope. It does not
reopen the failed RR design, establish a scheduler cause, qualify G2 or grant
promotion. Cycles remain raw counts, never converted to elapsed time.

Next, **separately release only the single already sealed reference-only
diagnostic**, if still decision-relevant, using explicit authorization and the
55-file identity plus this qualified source overlay. The canonical single-use
claim must be absent before that release; no automatic campaign was queued.
Stop/retain the first failure without retry or threshold/warmup changes.
No candidate block follows, even if the diagnostic completes.

NO_CHANGE remains installed. Full-model/default performance, G2–G5,
real-workload latency/VRAM improvements, matched ceilings, convergence and
measured transfer savings remain unestablished. Transfer release/retention
discipline only after recipient platform/ownership/counter mapping; recipient
campaigns and upstream PR remain deferred.
