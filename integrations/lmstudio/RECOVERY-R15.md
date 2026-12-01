# R15 — repair Windows cancellable reads and explicit Node resolution

Parent: `9cbf0b6b771791d4532496b72c23958c746208ae`.
R14 exact GitHub readback passed for all 22 changed paths; default-branch
index `d5058ab94ab804e22be3f853ec65f32812b1bd8f` also matched exact bytes.
Continue R13 protected requirements and v0.3 authority. Canonical standalone
methods remain unavailable; actual operations are constrained defect diagnosis,
baseline/post-change experiment and same-model review, not native named methods.

## Originating defects and repairs

R14 Windows baseline retained two cancellation failures. The disconnect watcher
detected cancellation, but cross-thread socket shutdown did not consistently
release a pending Windows upstream read. A handler-owned `CancellableReadSocket`
now checks cancellation at bounded receive intervals. It hides polling timeouts
from Python's buffered SocketIO and preserves the actual configured read deadline.
Only the handler aborts the controller lease; no extra engine-stop owner, retries,
weight copies, new service or alternate runtime was added. The socket adoption
is for the existing plaintext loopback HTTP connection, not a TLS implementation.
Four new real-TCP tests cover delayed headers/body, cancellation without peer
shutdown, actual timeout and EOF. Existing cancellation and cleanup-fault tests
remain unchanged and pass; deadlines were not relaxed.

R14 SDK preflight required npm on PATH despite an installed compiler; supervisor
and integrated driver required Node on PATH. Add `--node <installed executable>`
to all three. `tool_paths.py` validates explicit paths, without PATH modification
or installers. SDK preflight invokes the installed TypeScript compiler directly.
Explicit CLI resolution remains unchanged. Two tests cover no-PATH resolution,
invalid path refusal, unchanged environment and SDK checking without npm.
The original source remains recoverable at immutable R14 and through its
archive manifest; do not expect modified files to match the original manifest.

## Validation and negative evidence

Anaconda Python 3.14.6 / Windows:
- Targeted read/cancellation/startup/HTTP checks: 26 ran, 25 passed, 1 existing skip.
- Complete current suite: **77 ran in 8.007 s, 60 passed, 17 skipped, zero failures**.
  All original 71 cases are included; the 17 skips are still qualification holds.
- Node v25.5.0: **17/17 passed**, 230.1285 ms.
- Cross-language catalogue experiment on Windows: passed exact `a,b,a,b` engine
  start sequence and final process release, JIT/warm/switch/TTL/cancel/reload/
  unload and stale-selection refusal. Real disposable inference processes,
  **not real Colibri or LM Studio inference**.

The first cross-language attempt failed with an indentation error introduced by
the executable-path edit. No process started on that attempt. Keep
`cross-language.log` and `results.json` as negative evidence. The one-line
indentation correction was retested in `cross-language-retry.log` (exit 0).
Do not erase the first failure or call this multiple clean convergence rounds.

Replay from `integrations/lmstudio`:

    python -m unittest -v
    <node> --test plugin-tests/catalogue.test.cjs plugin-tests/runtime.test.cjs
    python plugin-tests/gateway_live.py --catalogue --node <node>

Use the R13 lock with `npm ci --ignore-scripts --no-audit --no-fund` in the plugin
project before SDK/catalogue compilation. R13 `replay_recovery.py` is a historical
unchanged-archive-subset verifier; it will correctly report original-manifest
mismatches against repaired source. Use the current commands above for R15.

## Real profile and preflight, without live inference

A separate private session-project copy contains repaired source and installed
locked dependencies. The saved native setup was reused to generate a new private
gateway profile: 8001/8000, exact nonprivate test alias, TTL 180. Native setup
content remained unchanged. Catalogue preview and apply succeeded in that private
copy only; no actual paths or weights are copied into the generated module.
Prepared catalogue SHA-256:
`acd8ff7ae096a70bf0ba794d55fbb7db5b6f238dc680f7caeb372215d721c39d`.
SDK-aware `host_acceptance.py` preflight returned 0 with actual SDK 1.4.0 compiler
PASS and both ports free. `launch_session.py ... --node <installed node>` preview
returned 0, `ready_to_attempt_build: true`, exact direct dependency versions.
No native config or PATH was modified. Public preflight derivative omits unrelated
compute PIDs; raw receipts/profile/key remain restricted.

The user supplied an API-key file privately. An authenticated read-only LM Studio
`/api/v1/models` check returned 200: 22 catalogue entries, zero loaded instances.
Ollama's read-only `/api/ps` reported zero loaded models; neither service was
stopped. Approximately 75 GiB RAM was available. Desktop GPU allocations remain,
and WDDM per-process memory is unavailable. No native functionality acceptance
can be inferred from listing models alone. No key was printed, stored in source,
or passed as an engine credential.

## Gates and frontier

G06/G08/G09 PASS_SCOPED for executed fixture/read tests and explicit-path SDK
preflight. G00 partial (standalone methods); G07/G13/G14/G15 HOLD live GUI/product.
G10 retains negative baseline and indentation failure; G11 upstream read behavior
and local-tool requirements updated; G12 reuse existing process/lifecycle boundary.
G16 pending exact readback/default index; G17 full product HOLD. Remote source,
lock and runnable replay are available, but Windows console-group shutdown,
real model cancellation, physical VRAM, tool execution and native parity are open.
No convergence credit or product acceptance.

Next: bounded live direct/gateway acceptance on the now-observed idle inference
host, retain actual errors/process identities, then supervised generator GUI
comparison. Stop on unconfirmed ownership/cleanup. Native runtime registration,
manual GUI hooks and physical VRAM release still require direct evidence.
