# In-place desktop integration (experimental)

## Current qualified advancement overlay — 2026-11-28

At the user's explicit request, the existing installation now selects
`c/dory-optimized/dory.exe` for Dory. Its private adjacent CUDA/runtime DLLs
do **not** replace the shared backend used by other models. The original
root `dory.exe` and shared CUDA DLL remain unchanged.

The `qualified-v1` model-local profile enables the retained resident execution,
batch-8 causal prefill, bounded attention/KV, prefix reuse, original-weight
arena, packed prefill/serial decoding and exact radix sampler. Explicit
operator overrides still win. Depth, context, cache mode, authentication,
registrations and API capabilities are not changed by this profile. The old
startup banner is not a dispatch oracle; actual child settings and loaded
backend identity were checked.

Actual native desktop/API tests pass GPU/CPU reloads, streaming equivalence,
disconnect cancellation/recovery, unchanged Qwen compatibility and four-loop
Dory inference. The final selected model is **four-loop Dory on CUDA**.
The same API port8001, desktop UI port18790 and existing shortcut are used.
No additional permanent server was installed.

The native desktop's `--no-ui` option exposed a model-switch conversion bug.
Three adversarial controls reproduced it; the minimal UI repair strips only
UI-only arguments and preserves model/context/GPU/port/authentication options.
Fresh repaired regression passes **3104 tests/4057 subtests**,806 skips/
478 warnings. Source revision`6e39487b`; native artifacts remain the qualified
`1af3c5d5` build. Rejected grouping, unqualified Q-norm/scale and unpromoted
global selector defaults are **not** deployed.

Receipts: `installed-advancements-{deployment,verification,
repaired-g5-regression,first-attempt,ui-repair-tests}.json`.
The original GGUF hash is reverified as
`96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0`.
All61 protected hashes matched at installation; normal subsequent machine
metadata/log rotation is reported separately, not mistaken for a configuration
or model change.

Rollback is in the private backup folder
`dory-advancements-20261128T125222Z` under Local Colibri's `backups`.
Close Colibri, then run that folder's `rollback-dory-advancements.py` first
without arguments (verified dry-run), and with `--apply` only to revert.
It restores four source files and removes only four recorded runtime files;
changed or additional user files cause refusal. Model weights/configuration
are never removed. The initial-integration rollback below is historical;
use this newer checkpoint for the advancement overlay.

## Initial integration record

The development runtime can be overlaid on the existing Colibri installation;
it does not require another installation or a permanent inference server.
The desktop's normal model switch restarts its existing API on the same port.
`/v1/models` lists the **currently loaded** model, not every installed profile.

## Available profiles

Choose **Models → NVIDIA Nemotron-Labs Dory 1.0 4B Q5_K_M (loops N) → Use**,
then confirm the restart and open Chat.

| Recurrent depth | API model ID |
|---|---|
| 1 (recommended first, faster) | `dory-4b-q5_k_m-loops1` |
| 2 | `dory-4b-q5_k_m-loops2` |
| 3 | `dory-4b-q5_k_m-loops3` |
| 4 (checkpoint default, slower) | `dory-4b-q5_k_m-loops4` |

All profiles link the same unmodified official NVIDIA GGUF. Their registration
metadata—not the weights—stores the depth. The initial engine offloaded only
matrices; the current qualified profile above keeps execution and FP32 KV on
the GPU. The CUDA-capable engine retains a CPU path, and an independently built
CPU-only reference executable remains alongside the original engine.
The existing GPU/CPU switch interface selects the path; the test runner also
exercises the normal `/models/use` route with `tier: "gpu"` / `"ram"`.

Desktop switches to Dory start with **2048 context tokens** and `per_loop`
cache. Thinking is **off by default for Dory only**, with a separate opt-in
under **Add → Reasoning** / Settings. Other models retain their existing
thinking preference. The current qualified profile batches per_loop prefill
causally; last_loop remains serial and every selected recurrent loop is retained.

The native engine also accepts `DORY_LOOPS=1..4`, `DORY_KV_CACHE=per_loop` or
`last_loop`, and `CTX` up to the registered maximum of 32768. Those are
advanced launch settings, not per-request API controls; the shipped profiles
use the qualified `per_loop` path and conservative desktop context.
Do not infer multi-token reference batching equivalence from `last_loop`
tests. Automatic resource planning/tuning is not calibrated for Dory.

## API and clients

Use the **existing desktop API base URL and authentication**, and select the
matching profile in Colibri first. Example request body:

```json
{
  "model": "dory-4b-q5_k_m-loops1",
  "messages": [{"role": "user", "content": "Say hello."}],
  "max_tokens": 64,
  "temperature": 0,
  "enable_thinking": false,
  "stream": true
}
```

The local OpenCode configuration can be extended additively with provider
`colibri-dory` and a restricted text-only primary agent `dory-text`. Select
`colibri-dory/dory-4b-q5_k_m-loops1` after loading that profile in Colibri.
Do not replace existing providers/defaults, and do not enable general coding
tools from this text qualification.

Actual OpenCode 2.4.2 text inference through the **installed** desktop API
passes. An additional isolated one-loop read-only tool-agent test passed
against the same qualified native engine; this does not qualify arbitrary
agent tools. Four-loop native/HTTP typed-tool tests passed separately.
User-facing OpenCode Dory models remain **tools disabled**.

**OpenBot execution is not verified.** The installed local-scripts CLI is
reachable, but it exposes only an existing unrelated agent and cannot create
a disposable one. That agent was not altered, run or reset. For manual text
testing, create a dedicated agent/account using OpenBot's OpenAI-compatible
provider UI, the existing Colibri desktop API base URL/authentication, and the
currently loaded Dory model ID. Disable tools/automation for initial testing.
The Dory integration does not change OpenBot's existing provider registrations.

## Evidence and limits

- `installed-desktop-acceptance.json`: discovery, CUDA and CPU inference, SSE
  equivalence, disconnect cancellation/accounting/recovery, Qwen inference,
  four-loop reload, and return to one-loop CUDA all passed.
- Actual installed HTML UI model-selection confirmation and a synthetic
  greeting were exercised in the browser. With Dory thinking disabled, the
  final response was `Hello!`.
- `installed-desktop-first-attempt.json`: retained diagnosis of the UI lifetime
  race found and fixed during repeated switching.
- `installation-preservation.json`: original GGUF hash/size, previous engine
  files, setup, other model metadata, compatibility gateway and auth unchanged;
  one final Dory process and no orphaned Qwen engine.
- Selected integration regressions: 247 tests ran, 12 skipped on Windows, no
  failures; separate model-specific JavaScript preference test passed.
- `installed-opencode-text.json`: actual installed API client result.
- Earlier numerical/build gates remain recorded in `STATUS.md`. Resident
  execution is now qualified within its recorded scope; NVIDIA's default
  activation-quantized arithmetic, Linux/upstream gates and general autonomous
  agent reliability are not thereby qualified.

Windows desktop switching uses optional `psutil` from the already available
Python runtime. This adds no dependency to the default CPU executable.
Foreign listeners, ambiguous owners and changed process identities are refused.
The overlay targets the source base recorded in the private backup manifest;
it is not an unattended updater for arbitrary Colibri releases.

## Backup and rollback

Before deployment, privately back up the installation, configuration/auth and
existing model metadata. Exclude checkpoint weights. The overlay records
before/after hashes and new metadata-only registrations in `dory-overlay.json`.

1. Close the Colibri desktop and stop its existing API with
   `python <installation>/c/coli stop --port <existing-port>`.
2. Validate with
   `python c/tools/dory_rollback_overlay.py --backup <private-backup-folder>`.
3. Repeat with `--apply` (and `--port` if not 8001). The tool refuses changed
   deployed files or new user files in the added registration folders.
4. Remove only the added OpenCode `providers.colibri-dory` and
   `agents.dory-text` entries, or restore the private global-config backup
   after checking for subsequent user changes. Remove the optional launcher
   shortcut if desired.
5. Open the original desktop normally. Its original setup/default model was
   never replaced.

The rollback restores only overlay targets and removes only recorded new engine
files / registration metadata. It never modifies or removes original weights.
Machine-specific manifests, configuration, launchers, raw logs and credentials
remain private and are not included in Git.
