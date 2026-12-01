# Experimental Colibri integration for LM Studio

## Current checkpoint: R27 — isolated cue repair and API switching

[Checkpoint-specific native cue repair](RECOVERY-R27.md) restored B's real chat
output, then a conditional manual A→B→JIT-A sequence passed: all three streams
had exact IDs, 9 output fragments and completion evidence. Outgoing owned
identities disappeared before each next load; GPU returned to 1536 MiB after
every stop. [Actual switching receipt](evidence/R27/cue-switch-redacted.json).
The assistant-header-only candidate failed safely and is retained; the successful
cue case needed no header suppression. Ten tests plus actual fragmented-stop
and shipped-template checks passed. Installed files were not changed: this is an
explicit experimental native-process shim, not a persistent native fix or GUI
acceptance. Full G17, tools, GUI and supported native integration remain open.

## R26 native leading-stop diagnosis

[Actual prompt/filter diagnosis](RECOVERY-R26.md) found a shipped-template mismatch,
but both native-rendered and shipped prompts generated raw output. A separate
control response began with `<|im_start|>` at offset zero: the installed chat
filters reduced 46 raw bytes to zero content/reasoning bytes and triggered stop.
No global stop bypass, installed-engine edit or switching retry was made.
[Actual filter evidence](evidence/R26/filter-check-redacted.json).
Ten affected tests passed; owned processes/listeners cleaned up. Checkpoint-specific
repair and real switching remain unqualified; full G17 remains HOLD.

## R25 direct-native diagnosis

[Direct-native diagnostic](RECOVERY-R25.md) reproduced R24 B's empty completion
with the same public prompt/settings, bypassing the bridge entirely: HTTP 200,
correct ID, finish/DONE, zero output. The bridge is not needed to reproduce the
failure; exact native/model root cause remains unproven. No switching retry.
Owned identities disappeared, test listeners closed; GPU returned 15481→1528 MiB.
Seven affected tests passed. [Actual receipt](evidence/R25/direct-live-redacted.json).
Switching, useful B inference and full G17 remain HOLD.

## R24 switching attempt — HOLD

[Distinct installed-model switching attempt](RECOVERY-R24.md) retained a real
negative result. A (Qwen3.5-9B) streamed successfully and was reclaimed before
B (Qwen3-30B-A3B) loaded. B returned a correctly identified but empty completion;
a bounded B-only diagnostic reproduced zero output. No B→A acceptance is claimed.
Both attempts cleaned up owned identities/listeners; native services and saved
configuration remained intact. [Original failure](evidence/R24/switch-live-redacted.json)
and [diagnostic](evidence/R24/switch-diagnostic-redacted.json).
Four focused tests passed. Real switching and full G17 remain HOLD.

## R23 supervised shutdown checkpoint

[Actual supervised shutdown during decode](RECOVERY-R23.md) passed its API/session
scope through `launch_session.py`: native writing with 52 tokens and 52 client
fragments immediately before a targeted supervisor CTRL_BREAK. Client stayed
connected; gateway/supervisor exited 0, all nine recorded owned identities
disappeared, test listeners closed and GPU-wide usage returned 8878→2203 MiB.
Watcher exited with Windows control-interruption status, not zero. The earlier
startup failure is retained. [Actual receipt](evidence/R23/shutdown-retry-redacted.json).
Full G17, GUI lifecycle, switching, tools and native-equivalent operation remain open.

## R22 decode cancellation checkpoint

[Actual decode cancellation](RECOVERY-R22.md) passed its API scope: native
`writing` with 6 output tokens and 6 client fragments before disconnect.
Unloaded observed after 5.528 s including telemetry; no owned identities survived.
GPU-wide usage returned from 8930 to 2195 MiB, within 4 MiB of before-load usage.
The R21 probe is reused via `--phase decode`; default prefill gate remains.
[Actual receipt](evidence/R22/decode-live-redacted.json). Full G17, GUI lifecycle,
switching, tools, active shutdown and native-equivalent operation remain open.

## R21 prefill cancellation checkpoint

[Real silent-prefill cancellation](RECOVERY-R21.md) passed its API scope:
native telemetry reported `reading`, 45093 prompt tokens and zero output tokens
before disconnect and at owned-stop entry. No owned identities survived; GPU-wide
usage returned from 11853 MiB before termination to its 2200 MiB baseline.
The native log also reported terminal cancellation acknowledgement after 0.9 s;
gateway still used its conservative process-termination fallback.
[Actual receipt](evidence/R21/prefill-live-redacted.json). GUI/decode cancellation,
warm retention on abort and full G17/native-equivalent operation remain unqualified.

## R20 loading cancellation checkpoint

[Actual loading cancellation](RECOVERY-R20.md) passed its API scope: disconnected
at 4.748 s while loading, before observed readiness/response; owned stop entered
61 ms later and unloaded was observed after 5.667 s including telemetry.
No owned creation identities survived; GPU-wide usage returned to its 2200 MiB
baseline. [Actual redacted receipt](evidence/R20/loading-live-redacted.json).
This is the existing process-termination fallback, not GUI cancellation or native
acknowledgement. Prefill/decode, active shutdown and full G17 remain unqualified.

## R19 idle expiry checkpoint

[Actual 180-second expiry](RECOVERY-R19.md) passed: expiry stop entered at
180.375 s; unloaded was observed at 185.499 s including telemetry/cleanup.
No owned process identities survived. Identity-qualified engine dedicated-GPU
usage was 6735.586 MiB; GPU-wide usage returned from 8928 MiB to 2193 MiB,
within 1 MiB of before-load usage. This qualifies **idle** reclamation on this
host, not cancellation/active-shutdown or native GUI parity. Full G17 remains HOLD.
See the [actual redacted receipt](evidence/R19/idle-live-redacted.json).

## R18 native regression checkpoint

[Native LM Studio regression](RECOVERY-R18.md) passed actual load, two complete
streams and exact-instance unload using existing native defaults. Final native
loaded count is zero, catalogue remains 22 entries and runtime-list hash is
unchanged. The official LAN comparator revision-2 source is recovered privately
and fingerprinted, but not installed or compared. **The empty-disposable-chat
requirement still holds; no existing draft was changed.** Full G17 remains HOLD.

## R17 supervised registration checkpoint

[Actual supervised development session](RECOVERY-R17.md) passed SDK bundling and
generator registration; the [real GUI header](evidence/R17/gui-generator-header.png)
shows `dev/local/colibri-runtime`. Idle session shutdown returned 0 and test
listeners closed. No persistent install. **GUI generation is held to protect an
existing unsent draft.** An empty disposable chat/user interaction window is
required before continuing. Full native lifecycle parity remains unqualified.

## R16 actual API screening

[Actual Windows/Colibri API screening](RECOVERY-R16.md) passed direct/gateway
streaming, JIT, warm reuse, short-TTL unload, manual gateway load/unload and owned
process cleanup. [Redacted host receipt](evidence/R16/host-live-redacted.json)
contains actual measurements, not a fixture. Warm first-output screening delta
was 5.726 ms for one pair. **GUI/native-control, tool, phase cancellation, console
shutdown and attributable physical VRAM gates remain open.** No full parity claim.

## R15 repair checkpoint

[R15](RECOVERY-R15.md) repairs the demonstrated Windows upstream-read cancellation
defect and supports explicit `--node` paths without PATH edits. Current replay:
**60 passed / 17 skipped Python cases; 17/17 Node cases; cross-language Windows
disposable-process experiment passed**. SDK-aware host preflight and supervisor
preview pass. Real model/GUI/VRAM acceptance remains pending. Use R15 replay
commands; R13's verifier deliberately checks the unchanged original archive.

## R14 source recovery baseline

The supplied archive is now verified: **84/84 manifest hashes match**.
Read [R14 source recovery and failing Windows baseline](RECOVERY-R14.md).
All original runnable source/tests are recovered; the original README is kept
separately as [archive-v0.9.README.md](archive-v0.9.README.md).
The full Windows suite ran 71 cases: **52 passed, 17 skipped, 2 cancellation
failures**. Do not launch a real model until these failures are resolved.
Historical archive logs remain private; the exact source mapping and new
redacted evidence are under `evidence/R14/`. R13 is historical context below.

## R13 SDK checkpoint

Read [R13 Windows replay and SDK build](RECOVERY-R13.md) first. SDK 1.4.0
compilation now passes with a [resolved lockfile](plugin-overlay/package-lock.json).
Windows replay: 24 passed / 6 skipped Python tests; Node: 17 passed.
This is **not host acceptance**. The original archive remains unavailable in this
environment; do not reconstruct its missing source or launch a real engine.
The R12 description below is retained as historical recovery context.

Replay the recovered subset after `npm ci --ignore-scripts --no-audit --no-fund`
in `plugin-overlay/`:

    python replay_recovery.py --node <node-executable> --output <new-evidence-directory>

Use a fresh evidence directory. See [observed receipt](evidence/R13/receipt.json),
[dependency and emitted-build hashes](evidence/R13/dependencies.json), and
[Python](evidence/R13/python.log) / [Node](evidence/R13/node.log) logs.
No host profile, private configuration, weights or credentials are included.

Owner branch: feature/colibri-lmstudio. Start with [R12](RECOVERY-R12.md), then [R11](RECOVERY-R11.md) and [R10](RECOVERY-R10.md). Gateway, lifecycle and generator sources are recovered verbatim from v0.9. The original [archive manifest](archive-v0.9.SHA256SUMS.txt) covers the full archive, not just the mirrored 24/85 members. This index replaces the prior branch index, not the archive README.

## Reproduce the scoped gateway fixture suite

From this directory, Python 3.11+ (tested 3.13.5), no external dependencies:

    python -m unittest -v test_lifecycle test_completion test_gateway test_process test_profile_environment

See [R11 log](R11-gateway-tests.log). Loopback model catalogue, health, runtime load/unload and OpenAI-compatible chat completions are present. Configuration example is placeholder-only.

## Reproduce the recovered generator transport and catalogue

With Python 3.13.5, Node 22.16.0, TypeScript 5.8.3:

    tsc --target ES2022 --module commonjs --lib ES2022,DOM --strict --esModuleInterop --skipLibCheck --outDir plugin-tests/build plugin-overlay/src/runtime.ts plugin-overlay/src/catalogue.ts
    python -m unittest -v test_plugin_catalogue
    node --test plugin-tests/catalogue.test.cjs plugin-tests/runtime.test.cjs

The compiled file hashes match the original manifest; see [R12 evidence](R12-plugin-replay.log). The plugin wrapper and its [instructions](plugin-overlay/README.md) are present as candidate source, not SDK-qualified. Parent package QUICKSTART.md referenced there remains in the private original archive. No package lock is available. Do not run an installed or real inference engine from this partial recovery before host acceptance.

## Remaining custody and qualification

Native setup bridge, session launcher, host acceptance runner, remaining original tests and archive evidence are not yet fully mirrored. Retrieve the original private archive by its R10/R12 hash. Native lifecycle controls, actual LM Studio SDK compile and real Windows/Colibri/GPU operation remain unverified. Preserve independent owner branch; no engine or upstream release changes. G16/G17 full product HOLD.
