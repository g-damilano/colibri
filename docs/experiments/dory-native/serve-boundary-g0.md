# EXP-SERVE-BOUNDARY-001: CPU G0 preparation

Baseline: `be9f2b3456de80d1848247ac1b55a6025e4cfaa9`.
Requirements: ROADMAP R1/R2/R3/R4/R6/R9.

## Outcome

**CPU observer/matching G0 passes; GPU measurement is not admitted.**
`serve-boundary-g0-tests.json`: **59 tests /67 subtests pass**.
No production engine, gateway dispatch, installed file, weight or setting changed.
Observers live only in`c/tools/dory_serving_boundary.py`.

Current read-only ownership evidence is in`serve-boundary-ownership-g0.json`:
installed API owner verified, healthy, active0/queued0; one installed Dory GPU
engine **and one unrelated llama-server GPU process** remain resident.
This is a snapshot, not an exclusive lease or proof the foreign server is idle.
No switch, stop, inference or GPU benchmark was performed. Do not repeat the
QNS monitor's incomplete-coverage assumption to admit this screen.

## Matching proof—not just canned response comparison

The integration test uses the **real APIServer/HTTP chat handler, scheduler,
Engine constructor, SUBMIT writer, stdout dispatcher and UTF-8 decoder**.
Only Popen's native child is replaced by the existing protocol FakeProcess.
A second fresh fake-backed Engine takes the direct native route.

For short and long plain-user fixtures, each with stop and length endings:

- Independently literal expected ChatML prompt equals direct preparation.
- Actual outgoing HTTP/native SUBMIT **complete bytes** equal that literal
  plus the same header: request1,slot0,max32,temperature0,top_p1.
- The native wire's declared prompt length is UTF-8 bytes, not characters.
- Actual Popen child environments match after Engine context/profile setup.
  Qualified defaults are applied by the real `tune_child_env`, not copied into
  both mocked outputs. SNAP, THREADS, context/depth/cache, slots/output limit,
  CUDA/precision/arena/packed/prefix/radix settings and OpenMP knobs are compared.
- Adverse parent COLI_THINK1/COLI_TEMP1.7 cannot override explicit request values.
- A multibyte character split across DATA frames decodes identically.
- SSE prompt/completion usage matches observed Engine stats; total arithmetic
  and stop-versus-length finish are checked.

Synthetic prompt token count7 is **fixture data**, not actual tokenization
of either prompt. CPU G0 proves equal input bytes and tokenizer/engine selection
contract, not actual GPU tokenizer IDs. Runtime hashes, tokenizer identity,
native counts and output parity remain mandatory during future execution.

The initial experiment is intentionally narrow: one plain user message,
greedy32, no tools/reasoning/grammar, one slot, explicit stream usage.
Unexpected fields, boolean-as-integer substitutions, chat flavors and
unreviewed engine overrides reject rather than silently widening qualification.
This restriction is on the **observer experiment**, not Colibri capabilities.

## Boundary and prefix capture

- Local monotonic nanoseconds record native call→ACCEPT→nonempty callbacks→
  completion, and client send→headers→nonempty visible content→finish→DONE.
  Do not subtract clocks from different processes.
- Empty role events, headers and keepalives do not count as TTFT.
  Intervals are labelled visible-content chunks, not tokenizer ITL.
- SSE parser rejects missing/out-of-order completion/usage, stream errors,
  malformed content/counts and unexpected reasoning/tools.
- Native observer rejects callback-before-ACCEPT, duplicate ACCEPT and
  ACCEPT/DONE prompt-count mismatch. Observer timings include instrumentation
  overhead; synthetic-clock assertions establish semantics, not performance.
- Prefix lines have no request IDs. Single-slot serialized ordinal association
  requires exactly one line per warmup/timed request, matching prompt counts;
  missing/extra, malformed, partial reuse or a hit without device snapshot reject.
  Diagnostic presence alone does not prove successful prefill or generation.
- OS-level stderr file capture is scoped to exactly one selected private child;
  no PIPE backpressure or false engine timestamp from reader scheduling.
  Callers must close their Engine in a `finally` inside the capture scope.
  Zero/two/foreign/still-running children, preexisting redirection, overwrite
  and exceptional worker paths are tested. Capture never targets the installed
  runtime and never kills unrelated processes.

Real prefix miss/hit behavior remains **unmeasured**. The future executor must
close the worker, parse all diagnostics and validate every successful turn
before admitting its performance contrast. Token-count equality alone cannot
repair missing ordinal provenance.

## Failed preparation controls preserved

Two initial fixture failures are recorded in the test receipt:

1. The helper supplied a `preserve_thinking` keyword unsupported by the Dory
   renderer. Removed that keyword; HTTP dispatch already ignores this Dory
   option. No template or production code changed.
2. Fake DATA declared5 bytes for a four-byte UTF-8 tail. The real dispatcher
   correctly rejected the terminator; repaired the fake frame length.

Neither was a GPU correctness/performance failure. Final focused rerun includes
existing Dory gateway/install/frontier tests and base-wire/seed/dispatcher
regressions. Full G5 is not claimed or warranted for an unused CPU observer.

## Next admission

The observer is tested; a capped private worker/controller still needs wiring
to identity and resource guards. Preserve `FRONTIER_NEXT.md`'s eight-start/
16-request/five-GPU-wall-minute initial cap and separate confirmation admission.
Before execution: obtain a genuinely exclusive idle handoff, verify current
ownership/counters, start valid competing-activity observation before warmup,
and guarantee normal installed restoration plus real inference afterward.
Do not stop the unrelated server without its owner's authorization.

If exclusive access is unavailable, CPU-only worker/controller preparation or
packed-code/compiler G0 can proceed. Native/HTTP TTFT, hardware ceilings,
actual-agent tool latency and transfer savings remain open.

## Transfer scope

The monotonic/SSE observer, usage invariants, OS stderr capture and matching
recipe are infrastructure reuse. Dory ChatML, profile whitelist and prefix
regex are architecture-specific adapters. Recipients require their own real
handler/transport tests; no recipient run, measured saving or prediction error
is credited.
