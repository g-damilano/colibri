# R17 — actual supervised SDK registration and GUI header; draft-protection hold

Parent: `e2203e46fa6ea1905ec8dba668fecd1f9ecd66d0`; all three changed paths
read back exactly from GitHub. Default index
`1c102cef8df3366daa7a2943c01df8d28d5115d1` matched exact bytes.
Keep v0.3 authority, protected requirements and method limitations from R13–R16.
No native standalone named-method execution, independent review, human acceptance
or convergence credit is claimed.

## Actual supervised operation

After R16 confirmed owned engine cleanup, used `launch_session.py <private-profile>
--node <installed-node> --run` in a separate test-owned Windows console.
Confirmed `local/colibri-runtime` had no existing persistent plugin directory.
The temporary private project contained prepared catalogue and locked dependencies.
The launcher passed actual SDK typecheck, started the real gateway unloaded and
started the installed `lms dev` watcher. The actual watcher log reports:

    Starting the development server for local/colibri-runtime...
    [esbuild] build finished, watching for changes...
    [Generator] Register with LM Studio

This advances beyond TypeScript compilation: the installed LM Studio dev watcher
bundled and registered the candidate. No `--install`, Hub publication, native
runtime replacement or model weight download occurred.

Window-only native capture shows **LM Studio 0.4.28** and the actual chat model
header **dev/local/colibri-runtime**. `evidence/R17/gui-generator-header.png`
is a reviewed crop excluding all private chat sidebar and input content. The
original full screenshot stays private; its hash and crop rectangle are recorded
in `session-receipt.json`. It proves rendered generator selection, not native
runtime registration or inference. No prepared model-choice field or native
load/unload behavior was accepted from this capture.

Windows UI Automation exposed only two descendants, so window-scoped Win32
PrintWindow/PostMessage inspection was used. `evidence/R17/window_probe.ps1`
preserves the exact helper source; PowerShell parser reported zero errors.
Window was restored when minimized. Only Chat/navigation, new-chat icon and
selector clicks were posted; no keyboard input, prompt replacement or submission.
Each action was checked against a fresh private capture. An initial minimized
window click was refused as outside bounds; no out-of-window click occurred.

## Protection hold and orderly stop

An existing unsent draft remained in the composer. The new-chat action did not
establish an empty disposable composer. Do not overwrite or submit user work.
GUI generation, settings, tools and phase-specific interruption therefore remain
BLOCKED pending an empty disposable chat and a user-controlled interaction window.
No real inference was initiated from the GUI in R17.

The first CTRL_BREAK attempt targeted the supervisor PID as a process group;
Windows returned **87 / invalid parameter**, no signal delivered. The recovery
route attached a helper to the dedicated test-owned console and sent CTRL_BREAK
to that console only. No unrelated console/process was signalled or force-killed.
The signal helper returned 1; retain this anomaly. The supervisor returned **0**,
and the actual log ends:

    Gateway stopped; owned engine cleanup confirmed by controller
    Session stopped; gateway reported successful cleanup. Physical VRAM release is not established.

Fresh listener inspection showed 8000/8001 absent while native 1234 and Ollama
11434 remained listening. Supervisor PID was gone. No model was loaded in this
supervised session. The console-wide event can reach child groups directly;
do not count this as proof of supervisor-only signal propagation, active shutdown
or full descendant containment. H14 is only partially exercised.

Post-stop authenticated LM Studio catalogue check: **HTTP 200, 22 entries,
zero loaded instances**. No persistent `local/colibri-runtime` plugin directory
exists. This does not independently prove every in-app plugin host was unloaded.
No service, native runtime setting or PATH was changed.

## Evidence, gates and next frontier

Public evidence: sanitized actual watcher/supervisor log, actual reviewed GUI
crop, structured receipt and capture helper source. Profile, credentials, full
screenshots, existing draft and unrelated host data remain RESTRICTED outside Git.
R16 actual API evidence and R14 failure baseline remain unchanged and discoverable.

G06/G08 PASS_SCOPED for actual SDK bundling/registration, rendered header and idle
session exit. G07 partial rendered-interface observation, not subjective usability.
G09 native service/catalogue preservation only, no native inference regression.
G00 methods partial; G13/G14/G15 HOLD for complete objective. G10 scope and signal
failure retained; G11 registration uncertainty reduced; G12 reused existing launcher
and a small window-only probe where UI Automation lacked controls.
G16 pending exact readback/current default index. G17 full product HOLD.

Required next action from the user: open an empty disposable LM Studio chat and
confirm it is safe for the agent to control it without concurrent input. Do not
clear the existing draft merely to satisfy a test. Then resume the supervised
temporary session and verify actual prepared model selector, cold/warm chats,
180-second expiry, manual native-versus-gateway controls, loading/prefill/decode
interruption, safe tool calls and active shutdown. LAN comparison needs a verified
comparator source/installation; installed manifest inspection did not find it.
Second-model switching, native inference regression and attributable physical
VRAM reclamation remain required; generator selection is not full native parity.
