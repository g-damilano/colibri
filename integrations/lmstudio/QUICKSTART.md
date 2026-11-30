# Colibri in LM Studio — v0.9 quick start

**Status:** experimental. The Python gateway, profile bridge and transport pass local tests. The actual LM Studio SDK, Windows containment and real Colibri model remain unverified. Use a dedicated idle test session. Do not evict unrelated models or expose the gateway on a network.

## 1. Reuse the existing Colibri profile

Extract the archive into a new directory. Open an Anaconda Prompt (or a terminal that uses the same Python 3.11+ interpreter as your working Colibri installation). Change to the extracted directory.

If you have completed the native `coli setup`, run:

```cmd
python setup_bridge.py --preview
python setup_bridge.py
```

The first command writes nothing. The second creates a new `config.json` and prints the model ID and gateway address. It does not load or download models. By default it reads `%LOCALAPPDATA%\colibri\setup.json` on Windows, the corresponding Colibri setup home on macOS/Linux, or `COLI_SETUP_HOME` if set. `--setup PATH` selects a particular profile. `--model-id ID` changes the adapter identifier. `--output PATH` writes another **new** profile file. `--idle-ttl 180` sets the idle policy (default 180 s, 0 disables expiry). Review `--help` for the ports and timeouts.

If there is no native setup profile, or if the profile is customised and the bridge rejects it, copy `config.example.json` to a new `config.json` and enter your actual Colibri launcher command and model path. The launcher must run the API in the foreground with the matching ID and loopback port. Use the same interpreter and known working backend options. Do not run setup again solely to satisfy the bridge. Do not paste secret keys into configuration files.

The bridge maps saved options; it does not validate the complete weight population, guarantee the selected engine is usable, perform automatic engine upgrades, or register every GGUF in LM Studio. Native profile version 1 is supported within the recognised option subset. The bridge refuses to discard unknown settings silently.

## 2. Verify the host before installing the plugin

Replace `MODEL_ID` with the printed ID; do not use it literally.

```cmd
python host_acceptance.py --config config.json --model MODEL_ID --receipt host-preflight.json
```

Inspect the result. Both ports must be free. Stop only a known test-owned Colibri process through its normal controls, and unload any native model yourself before the experiment. Do not stop another service. If preflight succeeds, use the following **only** on an idle dedicated test host:

```cmd
python host_acceptance.py --config config.json --model MODEL_ID --receipt host-live.json --run
```

See `HOST-ACCEPTANCE.md` for interpretation and remaining manual checks. A failed cleanup blocks further model loading. The runner may take time because it loads the actual configured model more than once. Its process and memory evidence must be reviewed; a closed listener is not proof of VRAM reclamation.

## 3a. Optional consolidated development session (v0.9)

Complete step 2 first. Confirm the local plugin identity is unused and that no native inference workload is active. Install the pinned dependencies once, from `plugin-overlay/`, with `npm install`. Return to the package root. Use:

```cmd
python launch_session.py config.json
python launch_session.py config.json --run
```

The first command is a read-only preview. The second prepares the catalogue, typechecks the installed SDK, starts the gateway in an unloaded state and starts `lms dev`. Do not run the separate gateway or watcher commands below at the same time. The launcher finds `lms` on PATH or in the documented `~/.lmstudio/bin` location; use `--lms "C:\path\to\lms.exe"` for a different installed executable. No PATH bootstrap, model download or native configuration change is made by the launcher. The CLI may manage its own dependencies. A failed build stops before gateway startup. This is a development session, not permanent plugin installation. Use Ctrl+C in the launcher terminal. Verify the actual GUI, run the H14 host check, and inspect the owned processes and VRAM after stop; a reported cleanup failure blocks restart. Windows console group delivery is not yet qualified.

The separate manual workflow below remains the fallback and the comparison arm.

## 3. Test the LM Studio generator

Start the gateway in a separate terminal:

```cmd
python gateway.py config.json
```

**First try the existing LAN Inference Endpoint generator**, without rebuilding the dedicated plugin. Use `http://127.0.0.1:8001/v1` (or your configured gateway port), a nonempty placeholder key, and the exact printed model ID. Select the generator in LM Studio. This is the no-change comparison arm, not a native runtime provider.

For the dedicated Colibri generator, prepare the catalogue from the package root using the actual gateway config:

```cmd
python prepare_plugin.py config.json
python prepare_plugin.py config.json --apply
```

The first command previews the model IDs and gateway address. The second writes only `plugin-overlay/src/catalogue.generated.ts`; no engine starts. This produces a build-time snapshot. Repeat preparation and rebuild/reload the plugin when the gateway catalogue or port changes. Do not put credentials in model IDs.

Open a second terminal in `plugin-overlay/`. Confirm that the local plugin identity is unused and that your LM Studio build supports plugins and the `lms` CLI. Then:

```cmd
npm install
npm run typecheck
lms dev
```

Stop if SDK compilation fails. Select the generator. Check the gateway URL **without** `/v1` (the prepared address is the new default; existing saved settings can override it). Select the model in the generator settings dropdown. Clear any saved manual ID override to use the dropdown. The automatic option is valid only for one live model; otherwise choose a configured ID or enter the exact manual ID. A stale explicit ID is rejected. Complete the GUI acceptance tests in `HOST-ACCEPTANCE.md`. Do not send attachments to this text-only generator.

Only after successful SDK and GUI checks, exit the development watcher. If supported by your version, install the local plugin persistently from its project folder:

```cmd
lms dev --install
```

This command is documented by LM Studio as a beta feature. It installs the plugin, not Colibri or the gateway. Do not use it to overwrite another plugin identity. The package does not start the gateway automatically with LM Studio. No Hub publication is required.

## 4. Operate the adapter

The first chat request loads the selected external model. A subsequent request reuses the resident model. The gateway unloads it after the configured idle period. Check `http://127.0.0.1:8001/health` for the actual state. The existing manual gateway endpoints are described in `README.md`. The native LM Studio load/unload buttons are **not** verified to manage this engine. Do not claim full UX parity from the endpoint experiment.

## 5. Stop the gateway

Use Ctrl+C in the gateway terminal. Wait for the shutdown result. The gateway stops admission, interrupts active connections, waits for controlled cleanup and unloads the owned engine. If it reports unconfirmed cleanup, do not restart or switch models until you have checked the owned processes. This path passed POSIX disposable-subprocess tests; Windows console handling and physical GPU-memory release still require host acceptance. Do not use forced Task Manager termination as an equivalent of orderly shutdown.

## Source authority and boundaries

- Colibri fork `g-damilano/colibri`, main: [native setup schema and launcher arguments](https://github.com/g-damilano/colibri/blob/main/c/setup_flow.py) (blob `298ad5c9a8fd491f7a61186e609183a3c98dc6e6`), [Windows entry point](https://github.com/g-damilano/colibri/blob/main/c/coli.cmd), [setup home and files](https://github.com/g-damilano/colibri/blob/main/docs/AI_SETUP.md).
- LM Studio: [generator contract](https://lmstudio.ai/docs/typescript/plugins/generator), [local installation](https://lmstudio.ai/docs/cli/develop-and-publish/dev), [native model lifecycle](https://lmstudio.ai/docs/typescript/manage-models/loading). Generator installation does not establish native lifecycle delegation.
