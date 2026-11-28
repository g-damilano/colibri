# EXP-SERVE-BOUNDARY-001: capped private controller, CPU qualification

Decision baseline: `681a4b485be4757b4e2b1724ce6193d44418951a`.
Requirement links: ROADMAP R1/R2/R3/R4/R6/R9.

## Outcome and evidence

**Controller/worker CPU tests pass; live measurement remains HOLD.**
`serve-boundary-controller-cpu.json`: **70 tests /102 subtests passed**,
including11 controller tests/35 subtests. No GPU inference or installed mutation.
The read-only snapshot in`serve-boundary-controller-ownership.json` verifies
the installed API owner, healthy active0/queued0, while one installed Dory
engine and one unrelated GPU server remain resident.

The new`c/tools/dory_boundary_controller.py` wires the schedule, private
subprocess watchdog, native/HTTP workload, artifact/settings checks, prefix
association and lifecycle finalization. It has **no implicit live-launch CLI**.
The internal worker entry requires a live parent identity and private start
gate; it is not an admission endpoint.

This is compositional CPU proof: synthetic campaign records exercise the
orchestrator; actual Python Engine/HTTP transport uses the existing fake native
process; separate real CPU-only Python children exercise Job/watchdog cleanup.
There is no claimed end-to-end CUDA worker, real prefix or latency result.

## Fixed design and stopping limits

- Eight attempted worker starts; no replacement after failure.
- Two balanced pairs per history: native→HTTP then HTTP→native.
  History order reverses in the second block.
- Each worker: neutral warmup → target miss → identical target hit.
  Thus **24 prefix records**,16 timed requests,8 scheduled warmups.
- Greedy,max32,top_p1,one slot. At most512 timed output tokens plus256 warmup
  tokens; EOS remains native. Warmups are outside timed-response summaries
  but inside the global campaign deadline and resource monitoring.
- Global300-second deadline, including startup/warmups/measurement; no retry.
  Parent watchdog stops a private worker even if Engine.generate stalls.
  Cleanup has bounded additional waits and is recorded separately; it cannot
  turn an over-deadline campaign into a pass.
- Attempted starts/reserved requests are distinguished from completed validated
  turns/tokens. An early failure never becomes evidence of zero attempted work.

## Identity and matching hard gates

`seal_files(paths, expected)` requires externally pinned engine, backend,
original model, config, tokenizer and loaded gateway/controller/observer source.
Full hashing—including the original GGUF—occurs **before** resource acquisition.
Ordinary file drift is checked throughout using size/mtime/file identity.
This is not an adversarial immutable-file guarantee.

Snapshot link must point to the pinned original GGUF; config/tokenizer must
belong to that snapshot; backend must be beside the selected executable.
The private worker checks actual child executable, actual environment and
loaded DLL path against the sealed paths. These live checks are implemented,
**not CUDA-qualified by the CPU fixtures**.

Effective profile includes context2048,loops4,per_loop,strict precision,
batch8,packed serial/prefill,arena,prefix and radix. Requested settings must be
the canonical allowlisted effective environment, with debug0. Installed API
credentials are not forwarded to the private native child.

Every returned turn must have:

- expected prompt hash/UTF-8 byte length,slot,max/sampler/grammar/logprob settings;
- positive bounded token counts and actual short≤128 /long1025–2016 history
  counts for timed turns—not profiler history labels;
- finite ordered ACCEPT/callback/completion timings and readiness timing;
- native/SSE usage and stop/length agreement; HTTP scheduler queue/slot/
  first-output/engine-call timings and successful, idle admission accounting;
- complete warmup/miss/hit prefix association, rejecting missing, extra or
  partial records; the diagnostic still has **no request ID**;
- paired native/HTTP visible **and raw callback** hashes, prompt/completion
  counts and finish identity.

Full three-request SUBMIT frame sequences—not merely frame counts—are compared
between actual Python native/HTTP transports in CPU tests.

## Ownership, activity and preservation

The stock`PreserveRuntimeLease` is **zero-installed-mutation**. It makes no
stop, switch, reload or installed inference call. The external sampler must
already represent a qualified, bounded, nonblocking live monitor and an
explicit exclusive lease for the selected device/process inventory.

Mandatory affirmative fields include ownership, exclusive GPU, healthy idle,
fresh monotonic observation, latched interval coverage,zero violations,
unchanged monitor generation and unchanged activity epoch/runtime state.
Missing, stale, restarted or reset coverage is HOLD. A transient violation must
stay latched through **startup, warmups, requests, cleanup and finalization**;
an idle final snapshot cannot erase it. Do not substitute periodic idle
snapshots for this contract or treat unrelated residency as permission.

Both acquisition and campaign baselines are deep copies. Reused mutable monitor
dictionaries cannot move the baseline. If the user selects a newer model or
does work, abort and preserve that newer choice; do not forcibly "restore" it.

Lifecycle finalization always attempts restore/verification, even on partial
acquisition failure. Work and restoration failures are distinguished. Success
is assigned **only after** worker cleanup, restoration verification and final
coverage/deadline checks. KeyboardInterrupt/SystemExit cannot persist a pass.
For the stock no-mutation adapter, restoration means verifying preservation,
not changing the installed state.

### Private process containment

Windows-only live process containment is explicit; other platforms reject
until separately qualified.

1. Child waits at a nonce-bearing start gate before any Engine/native spawn.
2. Parent assigns the private worker to its own kill-on-close Windows Job.
3. Only then does parent release the gate.
4. Cleanup terminates the Job, queries active membership to zero, closes it,
   and independently kills/reaps the exact Popen child if bookkeeping failed.
   Sampled descendant identities provide additional checks, not the sole proof.

The real CPU process test creates a grandchild and hangs, then verifies both
are gone after timeout. Another test injects early psutil AccessDenied and
verifies direct-child reaping. No broad process-name kills or unrelated-process
termination are used.

## Review chronology and uncertainty

Initial8 controller tests/26 subtests passed, but static challenge exposed
missing coverage for spawn/assignment race, early bookkeeping failure, shared
baseline aliasing, cleanup interval provenance and interrupted finalization.
Those were **proof gaps**, not measured GPU regressions. Repairs added gate/
Job membership verification, handle-based fallback cleanup, frozen baselines,
latched-monitor requirements and BaseException failure accounting.
The bounded re-review found no remaining specific blocker. Early uncommitted
stages have no separate compiled artifacts or invented source digests.

Remaining gaps:

- The platform-specific **live monitor/sampler and actual exclusive lease are
  not qualified or supplied by this library**. Core predicates are tested
  against synthetic monitor observations; they do not manufacture exclusivity.
- Actual CUDA loaded-module/environment checks, full original-checkpoint
  worker execution and real prefix/TTFT measurements still need admission.
- Windows Job behavior is tested here; Linux/other-device qualification remains
  open. Monitor perturbation must be recorded rather than subtracted as zero.
- No installed handoff/restoration adapter is promoted; use an already safe
  exclusive handoff or separately qualify one before live execution.

## Revised queue and transfer

1. Retain NO_CHANGE in the qualified installed engine.
2. Next serving work: CPU qualification of a bounded, latched live-monitor
   adapter, then fresh exclusive ownership/idle admission. Do not run while the
   installed GPU engine or unrelated server still owns resources.
3. Only then use the capped controller for the existing native/HTTP contrast;
   do not widen into another sampler grid or automatic confirmation campaign.
4. Packed-code/compiler G0 remains independent CPU work. Matched hardware
   ceilings, full-agent latency and transfer search-cost savings remain open.

Transferable: cap/watchdog/lifecycle/matching recipes. Architecture-specific:
Dory prompt/profile/prefix adapters and current workload-count windows.
OS-specific: Windows Job containment. Recipient campaigns remain deferred;
prediction error and measured search-cost savings stay null.
