# R23 — supervised active-shutdown qualification

Parent: `f98fa634c31ec36e5482db5eb177bedc6a0586f5`; default index:
`4ec83176820fd0a47fd3f1ae8efcb5e6e926d655`. Remote heads were checked first.
Keep the protected requirements and supplied v0.3 authority from R13–R22.
Canonical standalone methods remain unavailable. Actual operations are bounded
phase discrimination, source reuse, negative-route repair and sequential same-model
review, not native named-method execution, independent agents or human acceptance.

## Design and first negative result

The R22 probe tests client disconnect, not supervised shutdown. R23 runs the
actual `launch_session.py`, gateway and `lms dev` watcher while the API client
stays connected. Decode must be confirmed by native writing with positive token
counts and generated fragments at the client, with no terminal event.

R17's console-wide signal was not enough to establish supervisor-only propagation.
The new `windows_session_control.py` creates a separate owned console holder.
It starts the real launcher with CREATE_NEW_PROCESS_GROUP in that console.
An isolated helper attaches to that console, checks holder/supervisor console
membership, then delivers CTRL_BREAK to the **supervisor group only**. No group-zero
broadcast, unrelated-console signal, force-kill or restart on uncertain cleanup.
The probe checks PID plus creation identity and process-parent graph first.
This does not establish general Windows descendant containment.

The real disposable-console OS fixture passed, separately from product acceptance.
First affected tests: 18 passed in 0.587 s. The first live-mode attempt then
failed before gateway startup: the harness passed `--project`, but the launcher's
CLI did not expose its existing internal project argument. Supervisor exit 2,
holder exit 2; no model or signal. GPU-wide usage stayed 2203 MiB. The failed
original receipt, selected CLI failure log and executed-source inventory are
retained. This is an actual instrumentation/startup failure, not engine rejection.

Exposed `--project` in `launch_session.py`, forwarding it through inspection,
catalogue generation, SDK compilation and supervisor cwd. Default plugin-overlay
is unchanged. Added structured owned-child exit diagnostics without argv/config.
New CLI forwarding test plus original launcher tests passed: **26 cases,
24 passed, two POSIX-only skipped**, in 0.571 s. This includes the real Windows
console fixture and R21/R22 affected gates, not redundant real inference reruns.

The session uses a private copy of the existing plugin-overlay and installed
pinned dependencies. No install, PATH change, model download or weight copy.
The actual launcher still compiles SDK 1.4.0/TypeScript 5.9.3 before starting.
Source inventories distinguish the failed attempt from the repaired retry.

Replay only on a confirmed idle authorized Windows host, with an existing private
SDK-project copy, exact model profile and installed Node:

    python -m unittest -v test_launch_session test_windows_session_control test_session_exit_evidence test_active_shutdown_acceptance test_prefill_cancel_acceptance test_decode_cancel_acceptance
    python active_shutdown_acceptance.py --config <private-profile> --model <exact-ID> --project <existing-private-SDK-project> --node <existing-node.exe> --receipt <new-private-preflight.json>
    python active_shutdown_acceptance.py --config <private-profile> --model <exact-ID> --project <existing-private-SDK-project> --node <existing-node.exe> --receipt <new-private-live.json> --run

Do not overwrite receipts. Startup is bounded at 120 s, decode observation at
30 s, orderly session exit at 105 s. An uncertain targeted signal is not retried.
A cleanup HOLD requires owned-console inspection before another session.

## Actual repaired attempt

Read-only preflight exited **0**. The repaired attempt exited **0** with
**PASS_SCOPED**. Original private receipt SHA-256:
`cb69db28f78e14f03ab363939b4c887850851c94d6c8dc8966929186a8097750`.
The earlier startup failure SHA-256 is
`71ee6aac8d6648923245fff6dfae897ba8064b651e1ee2ff72b6de60161c934f`.
No successful run was repeated for cosmetic evidence.

The actual launcher typecheck passed before spawning; the real watcher reported
esbuild build finished. These observations are session/build evidence, not native
runtime registration or GUI inference. Generated content was requested through
the gateway API, not through the LM Studio generator; the actual watcher was
running concurrently and was supervised.

First decode observation at 0.312767 s: native writing, prompt_tokens=37,
tokens=9; client fragments=11. These independently timed snapshots need not have
equal counts. After process-identity verification, the immediate pre-signal
recheck still showed native **writing, tokens=52**, and **52 client fragments**,
no terminal marker or error, gateway active=1/generating. The client socket stayed
open. No client disconnect initiated this shutdown.

The targeted CTRL_BREAK helper exited **0**, broadcast=false, targeting only the
verified supervisor process group in the owned console. Signal control took
0.118252 s; the holder/session exited **0** after **2.617133 s** from control-helper
start, including identity/HTTP observation and helper overhead as applicable.
This is not a signal-delivery-to-kernel benchmark. There is an unavoidable small
interval between the last live HTTP snapshot and OS signal delivery.

Selected structured child evidence:

    {"session_owned_child": "gateway", "pid": 57192, "exit_code": 0}
    {"session_owned_child": "watcher", "pid": 39844, "exit_code": 3221225786}
    {"supervisor_pid": 40068, "supervisor_exit": 0}

Watcher `3221225786` is `0xc000013a`, Windows control-interruption status, **not
exit zero**. The launcher already permits an interrupted watcher when gateway
cleanup succeeds; that policy was not relaxed for this test. Thus orderly
coordinated gateway shutdown passed, but graceful watcher application teardown is
not established. The native log reports cancellation while generating and a
terminal acknowledgement at its one-decimal 0.0 s precision, not literal zero
latency. Gateway log confirms owned cleanup; supervisor log confirms completion.

The connected client's reader observed server closure and drained: 67 fragments
total, no terminal/completed response and no stream error. All **nine** recorded
creation identities disappeared, including holder, supervisor, gateway, watcher,
native engine/launcher and recorded helper descendants. Independent fresh
post-run identity inspection again found none. Ports **8000/8001** were closed.
No forced cleanup or unrelated-service signal was needed.

## Memory and preservation

| Phase | GPU-wide used (MiB) | Owned engine WDDM dedicated (MiB) |
|---|---:|---:|
| Before session | 2203 | no engine |
| Preloaded session | 8878 | 6641.558594 |
| After shutdown | 2203 | identity absent, not measured zero |

Preloaded engine working set: 7263.957031 MiB. All nine identities were absent
after shutdown; unavailable counters remain null. No memory sample was inserted
between confirmed decode and shutdown, to avoid delaying the causal signal.
This qualifies observed process-associated RAM/VRAM reclamation and GPU-wide
return to baseline for this run, not exclusive physical accounting, OS cache
eviction, general descendant containment or unbiased cancellation latency.
R19 WDDM shared-allocation limitations and R21 native-source/binary limits remain.

Postcheck: authenticated native LM Studio HTTP 200, 22 catalogue entries, no loaded
instances; Ollama zero loaded; native listeners 1234/11434 remained. Runtime-list
hash stayed `d168ff6075aa23436ff2bea8619e9891dbaf5abb5b5b599dc0878d2328bcffe5`.
The parent verified the private profile unchanged. No existing GUI chat/draft was
touched; no production deployment, engine edit or persistent plugin installation.

## Custody, gates and frontier

Public: probe, Windows targeted-control helper, launcher project/exit diagnostics,
tests, actual redacted preflight/failure/retry receipts, selected session logs,
original hashes, inventories and replay commands. Private: original logs/receipts,
installed native source, profile, credentials, model paths and temporary SDK copy.
No generated text or unrelated process command lines were collected. Source
fingerprints before/after the CLI fix are distinct; the earlier failed in-flight
source snapshot is hash-custodied, not represented as an independently checked-out
public historical tree. G17 source continuity is therefore not upgraded.

G06/G08 PASS_SCOPED for this supervised decode-phase shutdown, listener/process
cleanup and observed memory release. G09 native services/runtime preserved,
earlier native inference regression retained. G00 methodology/source limits
partial; G07/G13/G14/G15 remain held. G10 watcher status/causal/telemetry limitations
explicit. G11 targeted-supervisor Windows control knowledge expanded; G12 one
startup failure and one repaired real decode attempt, focused test reuse.
G16 pending exact GitHub changed-path readback and updated default index.
Full G17/MVP remains **HOLD**; no artificial convergence or parity claim.

Next ranked frontier: real distinct-model switching and safe tool calls, followed
by controlled LAN-generator comparison and supported native catalogue/lifecycle
integration. GUI selection/inference/lifecycle still needs an empty disposable
chat and safe interaction window. Qualify a machine-readable native cancellation
contract before attempting warm retention. Watcher graceful teardown and general
Windows containment remain separate from the successful gateway shutdown scope.
