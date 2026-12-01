# R16 — first actual Windows Colibri direct/gateway screening

Parent: `12ddeda06b65c2067e3071e448eb57814e7df591`.
All 16 R15 changed paths passed exact GitHub byte readback; default index
`95f98c110fa09982757dc701d67a38a02f5d2d46` also matched. Protected requirements,
method limits and explicit v0.3 orchestration remain as recorded in R13–R15.
This is a live API screening increment, **not native-equivalent product acceptance**.

## Preconditions and custody

Authenticated LM Studio catalogue check returned 200 and zero loaded instances;
`lms ps` agreed. Ollama read-only `/api/ps` also reported zero loaded models.
Both test ports were free. No unrelated service/model was stopped. Available
RAM was about 75 GiB. GPU allocations were desktop processes; no competing
inference model was observed. User goal authorizes the bounded test; no production
deployment, persistent plugin install, native configuration or runtime change.
The API key stayed in its supplied private file and was not passed as a Colibri
credential. Private profile, raw native logs, screenshots and original receipts
remain outside Git. No generated text was recorded by the acceptance runner.

Used original host runner with R15 transport/tool repairs in a separate private
project copy, Anaconda Python 3.14.6, Node 25.5.0, actual SDK 1.4.0 compiler.
Reused saved native CUDA profile/context 65536 through the bridge. Gateway
8001, engine 8000, single exact test alias; no model weight copies or downloads.
Profile idle TTL stays 180; the runner used its documented temporary 15-second
TTL for this bounded live experiment. No second model was configured/tested.

## Observed actual host receipt

`evidence/R16/host-live-redacted.json` is the actual host receipt derivative,
not the archived fixture receipt. It includes original receipt SHA-256, exact
test-owned process creation identities, times, complete-stream evidence and GPU
samples. Unrelated compute PIDs were removed. Originals remain restricted.

Runner exit **0**, final state **unloaded**, controller cleanup **true**.
- H01 PASS: ports/telemetry only, not GUI.
- H02 PASS: two direct actual Colibri streams complete, DONE and finish present.
- H03 PASS: gateway discovery remained unloaded; **not native GUI discovery**.
- H04 PASS: actual gateway cold JIT request complete.
- H05 PASS: warm request reused the same owned PID with no extra engine start.
- H06 PASS: shortened TTL reached unloaded; owned processes and listener exited.
- H10 PASS: gateway manual load/unload only; second model and native buttons untested.
- H12 PASS: normal idle/failed-case cleanup scope only; not console signal tests.
- H07/H08/H09/H11 BLOCKED by this runner: require targeted phase/GUI/tool checks.
- H13/H14 NOT_RUN: active console shutdown and supervised GUI session remain open.

Matched fixed short greeting, temperature 0, top_p 1, max_tokens 32:
| Arm | First output (s) | Total stream (s) |
|---|---:|---:|
| Direct first, after engine ready | 0.258554 | 0.377829 |
| Direct warm | 0.029165 | 0.139993 |
| Gateway cold, including engine load | 7.983723 | 8.175769 |
| Gateway warm | 0.034891 | 0.216447 |

Warm first-output difference: **0.005726 s**; total difference **0.076454 s**.
One matched pair is a screening observation, not a causal overhead estimate,
throughput benchmark or parity claim. Cold gateway time includes loading; do not
compare it directly with the preloaded direct first-output measurement.

Three starts/stops; each stop observed two owned process identities, root exited,
and no surviving descendants. A fresh post-run process-table check also found no
surviving owned creation identities. Test listeners 8000/8001 were absent;
native LM Studio 1234 and Ollama 11434 remained listening. `lms ps` still reported
no loaded models. This is native service preservation evidence, not native
inference regression acceptance.

GPU-wide used memory before/after each stop (MiB):
9690→2955, 9177→2383, 9383→2774. Fresh after-run sample: 2633 MiB.
Physical global memory release is observed alongside owned-process exit, but
desktop allocations vary and WDDM per-process memory is unavailable. Do not
claim exact exclusive attribution or a passed physical-VRAM gate from these
samples alone. The runner correctly retains that gate as UNVERIFIED.

## Additional mechanism research and gate accounting

Read official generator introduction: generators appear in the model dropdown
and replace the token source; this is not documented native runtime registration.
Installed `lms dev --help` confirms dev watcher and optional install; no install
was executed. Inspected installed plugin manifests did not find the requested
LAN generator (only built-in rag/sandbox manifests were discovered). Do not claim
an existing LAN comparison was performed or overwrite another plugin identity.
Correct runtime documentation URL recovered:
https://lmstudio.ai/docs/cli/runtime/runtime (the earlier shorter URL was 404).
It documents native runtime list/download/select/remove/update, not an arbitrary
external-process registration contract. Official native TTL reference:
https://lmstudio.ai/docs/api/ttl-and-auto-evict . Native TTL remains separate.

Windows UI Automation exposed only two descendants for the actual LM Studio
window. A private, window-only PrintWindow capture confirmed LM Studio 0.4.28,
native server running and no loaded models. It is not published because the
native server log includes host catalogue data. No GUI interaction is yet accepted.

G06/G08 PASS_SCOPED for the listed actual API cases; G09 service preservation
only, not native inference regression. G00 partial methods; G07/G13/G14/G15
remain HOLD for full objective. G10 actual host evidence distinguished from
fixtures and causal/VRAM limitations explicit. G11 new timing/process observations;
G12 bounded existing-runner screening, no broad optimization. G16 pending exact
readback/index; G17 product HOLD for GUI, signal, VRAM and method qualification.
No full parity, human acceptance or clean convergence credit.

Ranked frontier: supervised temporary generator registration and actual GUI
selector, native-vs-generator manual controls, phase-targeted cancellation,
shutdown and real safe tools; then second-model switching/native inference
regression and discriminating repeated overhead measurements. Keep fail-closed
cleanup and do not restart after uncertain ownership.
