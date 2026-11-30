# R14 — complete original source recovery; Windows cancellation baseline FAIL

Authority: supplied v0.3 directive (same hash as R12/R13), explicit recovery and
persistence procedures; standalone named methods still unavailable, no native
method or independent-agent review claimed. Sequential same-model review only.
Continue the protected objective and architecture in R13. No requirement relaxed.

Parent: `5b00f986deba9ee49b323386fa13a6de463f8a2a`, rechecked remotely before work.
User supplied both archives at authorized Downloads paths. Exact identities:
- handoff ZIP: `3cea8e9ecb78125119d28a82e949df6d1532532b725b6cdd2b94d55138a03768`
  (5 members, all 4 manifest entries verified).
- v0.9 ZIP: `a8356f0368353b9b104e0e8f56d473eed9003f00a2fc55f4fe25496104d581ec`
  (85 members, all 84 manifest entries verified).
- Nested v0.9 ZIP equals the separately supplied ZIP byte-for-byte.

Both were extracted into separate new private recovery directories, not over the
branch. Handoff START-HERE, original README, QUICKSTART, HOST-ACCEPTANCE and source
were read. All source, tests, instructions and original standalone compiled JS are
now recovered unchanged. `source-recovery.json` maps all 41 such archive members
to repository paths and SHA-256. Original README is `archive-v0.9.README.md`;
original manifest remains `archive-v0.9.SHA256SUMS.txt`. Existing overlapping
files matched exactly before copy. R13 lock and branch index were not overwritten.
The 43 historical logs and fixture receipt remain in the privately verified
archive, not indiscriminately published. They are historical fixture evidence,
not private-host acceptance. Their exact hashes remain in the original manifest.
The archive itself and handoff/directive stay private. Remote coverage after this
commit: 41/85 original members, including all original runnable source/tests.

## Observations

Full original Windows suite (`python -m unittest -v`, Anaconda 3.14.6):
**71 ran in 9.872 s; 52 passed, 17 skipped, 2 failed.**
The cancellation-during-prefill and cancellation-during-decode tests failed the
1.5-second cleanup observation. This is a real baseline FAIL, not acceptance.
`evidence/R14/windows-python.log` is a redacted derivative: integration root and
private fixture temp paths replaced; original preserved privately. No prompts
or credentials were included. Existing skips remain holds.

Targeted instrumentation showed downstream cancellation was detected and
`shutdown(SHUT_RDWR)` returned in 0.012 s, but the pending upstream read did not
start cleanup within 1.5 s. A repeated two-case diagnostic failed prefill while
decode passed. This points to interrupted-read behavior/races, not permission
to loosen test deadlines or skip the failing tests. Fix at transport ownership
level; revalidate downstream lifecycle dependencies before real inference.

Setup bridge default preview refused the saved engine/gateway port collision
(both 8001). Explicit `--engine-port 8000 --model-id colibri-host-mvp --preview`
passed. A new private profile was generated with gateway 8001, engine 8000 and
idle TTL 180. Native setup hash was unchanged. No model started or weights copied.
`host_acceptance.py` preflight returned 0 with both ports free and actual SDK
1.4.0 present. `--check-sdk` returned 1/BLOCKED because npm is not on PATH.
`launch_session.py` preview returned 2: direct dependency versions matched,
CLI was found, but Node was not on PATH. R13 had already compiled the real SDK
using explicit executable paths. Do not change PATH to mask the resolver gap.
Public preflight derivative omits unrelated compute PIDs; originals are private.
GPU per-process memory was unavailable under WDDM, so physical VRAM gate is HOLD.
LM Studio `lms ps` reported no loaded models; that does not reserve the whole host.

System receipt times were 2026-11-30T23:53Z; harness date is 2026-12-01.
Keep actual timestamps, do not rewrite them to imply a different execution time.

## Gate and development frontier

Custody: recovered source/docs/build VERIFIED_LOCAL with exact hashes, pending
immutable remote readback; historical logs LOCAL_ONLY; actual profile/host
receipts RESTRICTED. G16 pending source commit, exact readback and default index.
G17 HOLD for product; all runnable source recovered, but Windows cancellation
fails and SDK-aware supervisor/preflight resolution is blocked. G06/G09 FAIL
for the two cases; other fixture passes are scoped. G07/G13/G14/G15 remain HOLD.
No real engine, gateway service or plugin was launched. No parity or convergence.

Ranked next operations:
1. Repair cancellable upstream read handling without changing fail-closed
   cleanup or valid long-prefill behavior. Retain original fail evidence.
2. Add explicit installed Node resolution to supervisor/SDK check and experiment
   driver; do not require PATH edits or an npm reinstall for typechecking.
3. Replay all affected tests, 17 Node cases and the original cross-language
   disposable-process experiment. Preserve platform-specific limitations.
4. Prepare the real catalogue in a separate private project copy; run SDK build
   and read-only supervisor preview. Verify an idle, authorized host before live
   direct/gateway and LAN/dedicated-generator comparisons.
5. Complete actual GUI lifecycle, cancellation, tools, shutdown, physical memory
   and native regression gates; supported native registration remains unproven.

Recovery avoids reconstruction and preserves the original source baseline.
No measured product-performance improvement. This failed/blocked round is
persisted as evidence, not counted as a clean validation round.
