# R13 — Windows subset replay, resolved SDK build, archive recovery hold

Date: 2026-12-01. Owner: g-damilano/colibri, feature/colibri-lmstudio.
Parent and observed remote head before work:
`9c6c51e30f28d7778b330a5c6bbc12c90cff9190`.
Default branch observed: `34fef154e22e4e4252541e16dcc2f5652afa3c1a`.
This increment does not qualify or install the product.

## Objective, method authority and protected requirements

Continue R12, not a new implementation. Keep native-equivalent practical
discovery, selection, manual/JIT loading, warm reuse, configurable 180-second
idle unload, switching, cancellation, streaming, settings and tool calls as
requirements. Keep Colibri adaptive SSD/RAM/VRAM placement, exact model IDs,
one active external model, fail-closed cleanup and native LM Studio operation.
Keep TypeScript generator → loopback gateway (default 8001) → owned foreground
Colibri. Do not replace native runtime registration with connectivity. Do not
duplicate weights, rewrite llama.cpp, change PATH, download models, stop other
services, merge production code or deploy.

The supplied `adaptive-role-gated-v03.md` was read from authorized local Downloads.
SHA-256 `8e0522f9b5df3687e38c91e98cf664eae46203f2e3ab8d42b6d6277495628dd7`
matches R12. Keep its private custody. The explicit recovery, persistence,
implicit-specification and experimental orchestration procedures in v0.3
are applied. Standalone CALR/CALR_ROUTE, RVR-CALR, INTERPRET, KICE, AKSA,
DoE and INCREMENTAL source versions remain unavailable; no native execution of
those methods is claimed. The actual substitutes are source recovery, explicit
requirement preservation, a NO_CHANGE fixture comparison, locked compilation,
and sequential same-model review. No independent-agent or human acceptance.

## Recovery and host inspection

An independent checkout was made. Existing dory checkout has user changes and
was not modified. Direct GitHub Git transport now works; this changes the
prior DNS prerequisite. Remote branch equals the authorized R12 checkpoint.
The original manifest hash is verified:
`f663de348465be9aaec730b9e7b4e2470e1597e05841339f167e69d134927172`.
Checkout was materialized without automatic CRLF translation. Original
gateway/module hashes match. No original engine or adapter source was edited.

The ZIP was not found in a recursive user-profile filename search or the
bounded follow-up search for lmstudio artifacts in Documents/Desktop/Downloads/
Temp. It is not attached to the local workspace. R10's alternate private file
library route has no available accessor in this environment. Required identity:
`colibri-lmstudio-v0.9.zip`, 130870 bytes, 85 members, 84 hashed,
SHA-256 `a8356f0368353b9b104e0e8f56d473eed9003f00a2fc55f4fe25496104d581ec`.
Do not claim the ZIP verified in R13. No missing file was reconstructed.

Custody:
- Original mirrored source/manifest: VERIFIED_REMOTE at R12, exact local hash
  verification in `evidence/R13/receipt.json`.
- Complete package: PARTIAL_REMOTE; still only 24/85 original members mirrored.
  Two additional standalone JS files were regenerated with matching hashes,
  not recovered from the archive and not counted as new remote source custody.
- `setup_bridge.py`, `launch_session.py`, `host_acceptance.py`, original
  README, QUICKSTART, HOST-ACCEPTANCE, remaining tests and cross-language
  drivers: UNAVAILABLE here. Hashes/paths remain in the original manifest.
- Saved host configuration: RESTRICTED, inspected locally only. It exists,
  reports ready/CUDA/context 65536, and references existing model directory and
  engine files. Its paths, model identifiers and full values are not published.
- Named standalone methods: UNAVAILABLE; source-defined execution HOLD.
- npm dependencies: resolved public registry artifacts with integrity hashes
  and versions in `plugin-overlay/package-lock.json`.

Observed host: Windows, Anaconda Python 3.14.6; LM Studio product 0.4.28.0,
CLI commit 43d4b26; bundled Node v25.5.0. Colibri installed tree describes
v2.2.0 but has local modifications; do not assume byte identity with branch
base or overwrite them. RTX 5080, driver 621.40, 16303 MiB total, 3448 MiB
used and 1% GPU utilization at the initial sample. Listener 127.0.0.1:1234
already present, no listeners observed at 8000/8001/8080. `lms ps` reported
no models loaded. This does not prove the whole host is idle or reserved.
Selected native runtime: cuda12-avx2@2.83.0. No native selection changed.

## Experiments and retained negative evidence

NO_CHANGE comparator: original R12 source and existing fixtures. First Windows
run: 30 tests in 4.264 s, OK, six skips. Repeated once to capture clean UTF-8
logs with the reusable recovery runner: 30 in 3.764 s, **24 passed, 6 skipped**.
No convergence rounds are credited for repetition. Skips explicitly cover
Windows containment, cancellation/owned process exit, process lifecycle,
occupied ports, POSIX reuse and saved-environment real-process behavior.
Do not report 30/30 pass, full 71-test replay, or Windows process acceptance.

`npm` was not on PATH. A separate temporary npm 11.6.4 registry package was
used with LM Studio's bundled Node. No installed software or PATH was changed.
`npm install --ignore-scripts --no-audit --no-fund` resolved 16 packages.
Direct pins remain SDK 1.4.0, zod 3.24.1, @types/node 20.14.8 and TS 5.9.3.
The actual SDK `tsc --noEmit` returned 0. Full `tsc --project
plugin-overlay/tsconfig.json --outDir <evidence-build-directory>` returned 0
and emitted six JS modules. `npm ci --ignore-scripts --no-audit --no-fund`
then rebuilt the same six hashes. The lock SHA-256 is
`8788a0a3967bc43f81772dba2b1b0b031f2cf2eed67056dbbc890f414209c82d`.
No install scripts were run. No security-audit or dependency vulnerability
qualification is claimed.

Node fixtures: **17/17 passed**, none skipped, 246.2412 ms first run;
clean captured replay is in `evidence/R13/node.log`. Standalone compiled
catalogue/runtime hashes match the archive manifest:
- catalogue: `cb0c71272340ade0d275f3eaf89bbd2c0ed99b0725edea3dc5bdc5debee503f1`
- runtime: `ea350c825cc029a116bb2292bf1201e8ab84777bba3ffc224822fe683cb43904`

`replay_recovery.py` is new recovery tooling, not an unavailable original
fixture replacement. It checks the archive manifest, records missing files,
runs only the available subset, compiles SDK/transport and captures logs.
An append-only guard was added after the captured replay; invoking it against
the existing receipt correctly returned 1 without overwriting evidence.
`dependencies.json` separately records the locked rebuild and emitted hashes.
SDK emitted output is reproducible, not shipped as an installed plugin.

## Native mechanism research and interpretation delta

Read on 2026-12-01:
- https://lmstudio.ai/docs/typescript/plugins/generator/text-only-generators
  documents generation fragments, custom configuration and AbortSignal.
- https://lmstudio.ai/docs/typescript/manage-models/loading documents
  `.model()`, `.load()`, `.unload()` and idle TTL for LM Studio-managed models.
- Installed `lms runtime --help` lists ls/select/remove/update/get/survey.
  `lms runtime ls` lists installed native engines, not this external generator.
- Attempted https://lmstudio.ai/docs/cli/runtime returned 404; no retry loop.

These are distinct supported control surfaces. None of the inspected sources
establishes registration of an arbitrary foreground Colibri process into the
native model catalogue/runtime. Do not infer global impossibility from this
limited research. Vendor/runtime extension contracts still require evidence.
SDK compilation removes the previous compile uncertainty only; it does not
prove plugin bundling, dev registration, GUI rendering, inference or native
lifecycle parity. Manual load/unload remains a gateway route in current source.
No architecture change is justified yet; keep future engine extension at the
existing lifecycle engine interface, with no new engine implementation.

## Roles, gates, continuity and ranked frontier

Coordinator recovered the source and selected low-risk replay/SDK compilation.
Interpreter retained the protected lifecycle objective. Researcher separated
documented controls. Architect retained current boundaries. Developer added the
lock and recovery runner only. Same-model reviewer checked hashes, skipped
tests, compiled outputs and limits. No new UX/human validation was available.
Originating blockers are source custody and host qualification, not permission
to invent the missing supervisor or relax the objective.

G00 partial (archive/method custody); G01-G05 protected intent/architecture
retained, no new whole-product certification. G06/G08/G09 PASS_SCOPED for the
available fixtures and SDK compilation. G07/G13/G14 HOLD GUI/live host.
G10 observed logs/hashes and explicit skips; G11 compilation uncertainty reduced;
G12 reuse existing code and bundled tools; no measured inference/development
speedup. G15 open; no clean convergence or native parity claim.
G16 pending exact GitHub readback of this increment and default-branch index;
report actual commit IDs externally after publication.
G17 HOLD for complete product and host continuity. Scoped source/lock/build
replay is demonstrated; complete archive, canonical methods, Windows process
containment and actual host acceptance remain missing.

Required now, ranked:
1. Owner must provide the original ZIP through an accessible authorized path.
   Verify hash, extract separately, check all 84 hashes, preserve original
   README separately from this branch index, then publish permitted exact source.
2. Replay all 71 Python/17 Node fixtures and original cross-language experiment.
   Preserve Windows skips as holds; do not convert them to passes.
3. Read QUICKSTART/HOST-ACCEPTANCE; run setup bridge preview against restricted
   existing config; generate a new profile/catalogue, keeping private data local.
4. Run original host preflight. Establish idle authorized host ownership before
   supervised live direct/gateway and LAN/dedicated-generator comparisons.
5. Verify GUI lifecycle, loading/prefill/decode interruption, tool calls, native
   regression, physical VRAM release and measured inference overhead. Repair
   demonstrated defects at their owner level.
6. Resolve native registration/lifecycle extension contracts with evidence.

No production service, gateway, plugin or real model was started/stopped.
No weights downloaded. Full delivery remains blocked on original source custody;
request the ZIP rather than manufacture acceptance.

Persistence observation: the first local commit attempt failed because this new
checkout had no Git author identity. No commit was produced and the following
push was a no-op. A repository-local OpenCode agent identity is used for retry;
no global Git identity is changed.
