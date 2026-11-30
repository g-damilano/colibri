# Colibri external runtime gateway — experimental v0.9

Purpose: provide Colibri model discovery, just-in-time loading, idle unloading, switching and streaming to the existing LM Studio LAN Inference Endpoint generator. Do not modify LM Studio or Colibri. This is a prototype plus a separate LM Studio generator source candidate, not an installed plugin or production runtime. Native LM Studio model-management controls have not been verified to delegate to generators.

## Local test

Python 3.11+; no third-party dependencies.

```cmd
python -m unittest -v
```

The Python test suite includes 71 cases, with fake inference engines and real local HTTP subprocesses. See `termination-baseline.log` and `tests-v02.log` for v0.2 evidence, and `startup-baseline.log`, `startup-post.log`, and `tests-v03.log` for v0.3 evidence. It does not run a GGUF, measure VRAM, or test LM Studio. Windows process containment is unverified.

## Changes in v0.9 — supervised development session

After the original host preflight and disposable Colibri acceptance experiment, install the pinned dependencies in `plugin-overlay/` explicitly (`npm install`). From the package root, run `python launch_session.py config.json` for a read-only readiness report. Resolve each missing prerequisite. No subprocess is started during preview. The CLI is found on PATH or at `~/.lmstudio/bin/lms.exe` (Windows) / `~/.lmstudio/bin/lms` (other hosts); use `--lms PATH` for another verified location. No PATH or native configuration changes are made.

Confirm the local plugin identity is unused, the host is idle, and both ports are free. Run `python launch_session.py config.json --run`. The launcher prepares the generated catalogue, checks exact installed direct dependency versions, invokes the local TypeScript compiler against the actual SDK, starts the gateway and checks the unloaded state and exact model IDs, then starts `lms dev`. A failed SDK build prevents service startup. Use Ctrl+C in the launcher terminal to stop the session. A watcher or gateway exit is a session failure, even if the watcher returned zero. The launcher requests coordinated gateway shutdown and waits for both owned processes; an unconfirmed exit requires manual inspection before restart. It does not force termination or stop existing LM Studio/native models. The CLI watcher may manage its own dependencies as documented by LM Studio. No persistent installation occurs; do not use this while another development watcher or service uses the same identity/ports. The actual SDK, Windows process-group control, LM Studio rendering and GPU reclamation remain unverified.

Evidence: `session-baseline-v09.log` records absent launcher capacity, not independent runtime defects. `session-post-v09.log` records seven targeted passing tests; two POSIX subprocess cases confirm fixture PID disappearance after normal session shutdown and watcher exit. `regression-interrupted-v09.log` retains an interrupted combined run; completed groups `regression-main-v09.log` (56) and `regression-tail-v09.log` (15) together cover all 71 Python cases. `plugin-tests-v09.log` has 17 SDK-independent passing cases; `plugin-gateway-live-v09.log` confirms the unchanged integrated fixture behavior. Neither fixture experiment substitutes for a real host. Production gateway, lifecycle, generator and transport source remain unchanged from v0.8. See H14 in `HOST-ACCEPTANCE.md`.

## Changes in v0.8 — configured model catalogue in the generator

Use the **same gateway profile** for the gateway and generator setup. From the package root, run `python prepare_plugin.py config.json` for a read-only preview, then `python prepare_plugin.py config.json --apply` to update the local generated module. The command copies only the exact configured model IDs and loopback gateway URL. It does not copy commands, paths, environment variables, weights or credentials; it does not start an engine or modify the native or gateway profile. It replaces only its generated module, refuses a non-generated file or symbolic-link destination, and is idempotent for unchanged data.

The source candidate uses the documented LM Studio `select` configuration field. Choose a configured ID in the **generator settings**, or use the pre-existing manual ID override. Clear that override to use the dropdown. Automatic selection is only permitted if exactly one model is currently configured. The transport validates every selection against the live `/v1/models` endpoint. A stale explicit ID fails instead of falling back to another model. The generated snapshot is static at plugin build time: rerun preparation and rebuild/reload or reinstall the candidate after configuration changes. Existing saved global URL overrides may still take precedence; verify the active URL. SDK config migration and rendered UI remain unverified. Do not treat this setting as a native model catalogue or as manual native load/unload support.

Evidence: 64 Python tests (58 retained + 6 new), 17 SDK-independent Node tests (14 retained + 3 new), and the integrated catalogue experiment pass. `catalogue-baseline-v08.log` records the absence of the preparation module on the unchanged v0.7 baseline, not six independent runtime failures. `catalogue-post-v08.log`, `tests-v08.log`, `plugin-tests-v08.log` and `plugin-gateway-live-v08.log` preserve the post-change evidence. The integrated experiment compiles a temporary generated TypeScript snapshot and uses it to drive model selection through the Node transport, the unchanged gateway and real disposable inference subprocesses. It does not compile the SDK wrapper or execute LM Studio or real Colibri. No gateway/lifecycle/engine behavior was changed.

## Changes in v0.7 — coordinated gateway shutdown

Stop the foreground gateway with Ctrl+C in its own terminal. The gateway closes admission, interrupts downstream connections, waits for existing request handlers and the TTL worker to finish, then unloads the owned engine. It returns a nonzero exit code if cleanup cannot be confirmed. Do not restart after such a failure until the owned process tree has been inspected. This is orderly shutdown, not protection against forced termination or an operating-system crash. POSIX SIGTERM is handled; on Windows, forced process termination does not necessarily invoke the Python signal handler. Native Windows console behavior, descendant containment and physical memory release remain unverified.

Six real disposable-subprocess experiments compare v0.6 and v0.7. Five failures in v0.6 (interrupt while loading, prefilling or decoding, and SIGTERM while idle or prefilling) left the owned engine running after gateway exit. All six cases pass in v0.7, including the unchanged idle Ctrl+C control. See `shutdown-baseline-v07.log` and `shutdown-post-v07.log`. Complete regression: 58 Python tests, 14 Node transport tests and the cross-language disposable-process scenario pass (`tests-v07.log`, `plugin-tests-v07.log`, `plugin-gateway-live-v07.log`). No actual Colibri model, Windows process or LM Studio GUI was tested. The generator and configuration importer are unchanged.

## Changes in v0.6 — reuse a native Colibri installation

Read [QUICKSTART.md](QUICKSTART.md). If `coli setup` has completed, run `python setup_bridge.py --preview`, then `python setup_bridge.py` with the same Python interpreter that runs Colibri. The bridge reads the saved version-1 `setup.json` at Colibri's documented host location (or `--setup PATH`). It writes a **new** gateway `config.json`. The source stays unchanged. It uses the saved launcher and model directory, preserves supported context, GPU and tiering arguments, and passes recognised backend environment defaults to the owned foreground `coli serve` process. It binds the service to loopback, assigns an explicit model ID, and defaults to a 180-second idle TTL. Read the printed ID. Use `--model-id` to assign another ID; use `--output` for a different new profile file. If the native engine port is 8001, choose a distinct `--gateway-port` or `--engine-port`.

This is a narrow version-1 mapping of the current saved configuration, not a complete Colibri installer or a live catalogue. It rejects incomplete profiles, unrecognised options/defaults, credential fields and missing files. Do not assume it supports a customised or older installation. It does not call `coli setup`, import GGUFs, compile engines, copy weights, start or stop servers, or install the plugin. It does not reproduce dynamic upgrades or recomputation performed by native `coli start`. If the bridge rejects a profile, use the existing explicit manual config after reviewing the local branch. Validate the actual engine and backend on the host. Explicit environment values supplied by the operator take precedence over saved defaults, as in native Colibri. Keep API credentials in the operator environment, never in the profile. A configured native model is not evidence of readiness or physical memory release.

The previously ignored per-model `env` field is now validated and passed to the engine process. `profile-environment-baseline-v06.log` records the two failures with the v0.5 engine. `profile-tests-v06.log` records nine passing targeted cases (including a real disposable process with a generated profile). `tests-v06.log` records 52 passing Python cases, `plugin-tests-v06.log` 14 passing Node cases, and `plugin-gateway-live-v06.log` the passing integrated disposable-process scenario. The plugin source is unchanged. The documented `lms dev --install` route is now included in the quickstart for installation where supported; it is not verified in this environment.

## Changes in v0.5 — host acceptance runner

The next product gate is real Windows/LM Studio/Colibri integration. Do not mistake an increase in synthetic test coverage for product completion. The production gateway and generator source are unchanged from v0.4. New `host_acceptance.py` uses those implementations to execute a bounded direct-versus-gateway experiment on the configured host. Read the updated `HOST-ACCEPTANCE.md` before starting.

**Preflight (does not start an engine):**

```cmd
python host_acceptance.py --config config.json --model qwen27-colibri --receipt host-preflight.json
```

**Run real API acceptance, only on a dedicated idle test host after preflight:**

```cmd
python host_acceptance.py --config config.json --model qwen27-colibri --receipt host-live.json --run
```

Use the actual configured model ID, not the example if it differs. The runner never installs software, downloads weights, starts LM Studio, stops unrelated workloads, or modifies config. A second model requires `--second-model EXACT_ID`. Optional `--check-sdk` invokes only the installed project's typecheck; run `npm install` separately in `plugin-overlay/` if the required dependencies are missing. A failed SDK check is distinct from API acceptance. Do not run while a native model or another Colibri process is in use. Receipts must have a new filename, and contain no inference text, argv, credentials or unrelated command lines. Process/VRAM samples are evidence for inspection, not automatic proof of full reclamation.

Six additional tests verify the runner's behavior, including direct/gateway inference through real disposable subprocesses, PID-reuse discrimination, port refusal, opt-in execution, receipt preservation and missing SDK handling. `tests-v05.log` records 43 Python cases; `plugin-tests-v05.log` records 14 Node cases; `plugin-gateway-live-v05.log` records the repeated cross-language integration scenario. See `fixture-receipt-v05.json` for a clearly labelled non-Colibri fixture receipt. Real Windows, actual LM Studio SDK compilation and model execution remain unverified. H07–H09 and H11 remain manual/blocked; the automated suite does not exercise native GUI controls or prove physical VRAM release.

## Changes in v0.4

- `plugin-overlay/` contains a dedicated LM Studio generator source candidate and local manifest, with SDK 1.4.0 pinned from the public LAN adapter package. The Node transport uses the documented abort signal before discovery and generation, validates model selection, forwards sampling and output limits, handles UTF-8 SSE and reasoning, and buffers tool calls until complete valid terminal evidence. No retries or cloud fallback. The SDK package could not be installed (DNS EAI_AGAIN); the full wrapper build/render remains unverified. See `plugin-overlay/README.md`.
- The separate integration experiment found a genuine v0.3 defect: a stopped engine's TCP TIME_WAIT prevents the next startup with the old POSIX bind check. Use SO_REUSEADDR for the POSIX preflight only; an active listener is still refused. Do not extrapolate to Windows; Windows stop/restart still requires direct tests. See `plugin-gateway-baseline-v04.log` and `plugin-gateway-live-v04.log`.
- Verify 37 Python cases (35 unchanged regressions, 2 port reuse/occupied-listener checks), 14 Node transport tests and one cross-language integration scenario. The real local disposable subprocess is a fake inference server, not Colibri. Exact engine launch sequence proves warm reuse. Compile and test transport using:

```cmd
tsc plugin-overlay/src/runtime.ts --strict --target es2022 --module commonjs --lib es2022,dom --outDir plugin-tests/build
node --test plugin-tests/runtime.test.cjs
python plugin-tests/gateway_live.py
```

The integrated test is POSIX only. The test log files report executed results. For the first real-host experiment, follow `plugin-overlay/README.md` and `HOST-ACCEPTANCE.md`. The old generator remains a comparison arm, and existing curl management commands remain valid. The new generator can call discovery and generation; native LM Studio buttons, status display, catalogue registration, native GPU coexistence, and real model unloading are not implemented or verified. Do not use attachments with the new text-only generator.

## Changes in v0.3

- Reserve the lifecycle transition before blocking engine I/O; release the lock during startup and cleanup. The `/health` snapshot exposes `loading`, `unloading`, and `target_model`. Competing load, unload and generation requests receive 409 during an exclusive transition. Idle expiry skips reserved transitions.
- Monitor the downstream connection before starting a load or acquiring a generation lease. The foreground process launcher checks cancellation during readiness polling. On uncertain or cancelled startup, clean up the owned process before releasing the reservation; block replacement if cleanup fails.
- Preserve all 26 v0.2 tests and add 9 targeted startup/stop tests. Cold-start cancellation of an actual test subprocess is verified on Linux. A short disconnect-poll interval is not a hard cancellation deadline: subprocess launch, readiness I/O and stop may delay cleanup.
- `HOST-ACCEPTANCE.md` specifies the next real-host experiment. No native LM Studio control hooks or Windows GPU reclamation are claimed.

## Changes in v0.2

- Monitor downstream disconnect during upstream request/response I/O, including silent prefill.
- Confirm the SSE terminal `[DONE]` marker and any declared response length without modifying stream bytes.
- Hold the runtime lease until owned-engine cleanup succeeds or the controller enters fault. Retain model reuse on a complete valid response or explicit complete HTTP 4xx rejection.
- Reuse the engine if normal completion is established; do not replay interrupted requests.
- See `PROGRESSION.md` for evidence, open gates and the next experimental frontier.

## Experimental workstation setup

1. Stop a manually started Colibri server before testing. Do not stop an unrelated service. Ensure ports 8000 and 8001 are free. Do not load a native LM Studio model while testing this single-engine adapter.
2. Copy `config.example.json` to `config.json`. Set the real Colibri checkout directory, Python executable, imported Colibri model directory, model ID, supported backend environment and context size. Verify the exact `coli serve` command against the installed branch and use a foreground process. The example paths are placeholders. Add further model entries only with supported architectures and verified commands. For Windows, inspect the exact interpreter/launcher path first.
3. Start the gateway:

```cmd
python gateway.py config.json
```

4. Test discovery while the model is unloaded:

```cmd
curl.exe http://127.0.0.1:8001/v1/models
curl.exe http://127.0.0.1:8001/health
```

5. In LM Studio, install/run the existing `cyberjack/lan-inference-endpoint` generator. Configure Base URL `http://127.0.0.1:8001/v1`, a nonempty placeholder key, and an exact configured model ID, e.g. `qwen27-colibri`. The first generation starts Colibri. The next request reuses it. After the last request ends, the default idle TTL is 180 seconds; set `idle_ttl` in config (0 disables expiry). The gateway does not change LM Studio's native TTL settings. To use authenticated Colibri, set COLI_API_KEY in the gateway environment; do not put credentials in the manifest or logs.

6. Manual load/unload via gateway (not LM Studio's native buttons). Example in Command Prompt:

```cmd
curl.exe -X POST http://127.0.0.1:8001/runtime/load -H "Content-Type: application/json" -d "{\"model\":\"qwen27-colibri\"}"
curl.exe -X POST http://127.0.0.1:8001/runtime/unload -H "Content-Type: application/json" -d "{}"
```

7. Check status, process tree and actual VRAM before loading, during generation and after unload, using e.g. `nvidia-smi` and Task Manager. Do not assume listener termination proves memory release. Stop the gateway with Ctrl+C only after the request and any lifecycle transition finish. Active-handler shutdown is not yet guaranteed safe. Check for any remaining owned processes. If cleanup cannot be confirmed, do not start a replacement model.

## Boundaries

- Local loopback only; trusts local OS users/processes. No gateway authentication or remote use. Rejects browser Origin and non-JSON POST. Never expose on a network.
- One active request, one loaded engine; concurrent requests fail with 409 rather than silently evict a generating model. Explicit model allowlist; no commands supplied through HTTP. An occupied engine port is refused.
- Colibri process identity is checked by /v1/models; startup has a readiness deadline and exposes the transition state without holding the controller lock across engine I/O. The model catalogue is configured, not a scanner for all GGUF files. No automatic import.
- Passes request JSON and streamed response payload through unchanged; only chat completions, discovery, status, manual load/unload are implemented. No claim of actual tool-call/vision/reasoning parity, dynamic UI settings, native LM Studio /api/v1/models/load or unload delegation, or LM Studio server exposure.
- Cancellation during upstream prefill and decode is detected via the local downstream socket. An interrupted or incomplete response causes owned-engine termination before lease release; if cleanup fails, the gateway enters fault and rejects replacement. This is a conservative fallback, not native Colibri cancellation. Tests cover simulated inference and a real Linux subprocess, not Colibri or Windows. A TCP write-side half-close is interpreted as cancellation; clients must leave their socket open until the response finishes. Cold-start cancellation now covers generation and manual load. The engine checks cancellation between readiness probes; a probe can block until its socket timeout. Cancellation is not guaranteed instantaneous. Non-streaming response completeness is checked only for known Content-Length; a close-delimited malformed JSON body is not semantically validated. Already-delivered partial output cannot be retracted, and native client handling of truncated SSE is unverified. Windows taskkill tree cleanup is experimental; no guarantee of orphan-free stop or physical GPU release. No inter-engine GPU arbitration yet.
- Startup/cleanup failures are fail-closed where ownership cannot be confirmed. Status can become stale if an engine exits while idle until next load. No retries after uncertain completion. No automatic adoption of an existing process.
- Use only disposable test models and sessions for first live validation; do not use as your primary inference service until real-host gates pass.

## Source authority

- https://lmstudio.ai/docs/typescript/plugins/generator — generators replace token sources, appear in model dropdown.
- https://lmstudio.ai/docs/typescript/plugins/generator/text-only-generators — abort signal contract.
- https://lmstudio.ai/docs/developer/core/ttl-and-auto-evict — native lifecycle behavioural reference, not generator hook proof.
- https://lmstudio.ai/cyberjack/lan-inference-endpoint/files/README.md — existing endpoint adapter.
- https://github.com/g-damilano/colibri/blob/main/docs/api.md — foreground server, model discovery, chat/SSE; single loaded model.
- https://github.com/g-damilano/colibri/blob/main/docs/AI_SETUP.md — start/stop/status commands.
- https://github.com/g-damilano/llm_router/blob/main/README.md — separate provider transport/router; do not duplicate its policy or assume it manages engine residency.
