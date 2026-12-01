# R24 — distinct installed-model switching qualification

Parent: `6be521964d18a15abded477867b18454648949bf`; default index:
`06bc917635b6c05bb798fb012a1b9aab7943e937`. Remote heads were checked first.
Keep protected requirements and supplied v0.3 authority from R13–R23. Standalone
canonical methods remain unavailable. Actual operations are configuration identity
discrimination, a bounded switching sequence and sequential same-model review,
not native named-method execution, independent-agent or human acceptance.

## Model identity, source authority and preparation

Read the actual saved setup and existing model descriptors instead of assuming
display names identify weights. The saved setup display name is Qwen3.6-35B-A3B,
but the established R14 `colibri-host-mvp` profile points to **Qwen3.5-9B Q6_K**,
model_type `qwen3_5_text`. A proposed second Qwen3.5-9B profile was refused as an
alias before process launch. That actual preparation refusal is retained in
`evidence/R24/alias-preparation-refusal.json`, not counted as a failed host run.

Selected the distinct existing **Qwen3-30B-A3B Q4** installation, model_type
`qwen3_moe`, for ID `colibri-switch-qwen3-30b`. Both descriptors link to already
installed GGUF files; actual byte sizes are **7359259040** and **18556685824**.
Distinct resolved paths, OS same-file identity and GGUF header are checked.
No full multi-GB weight hash is claimed. Configuration/descriptor hashes and
installed registry hash are in `evidence/R24/model-preparation.json`.

The installed native family registry includes both model types in its qwen36
engine family. This is source-level support evidence, not proof that either
particular binary implements every registry capability. Installed source custody/
binary-equivalence limits from R21 remain. The saved setup display name mismatch
does not invalidate earlier measured token/phase evidence, but earlier display
names must not be used to infer an unmeasured model identity.

Created a **new private** two-model gateway profile: the first R14 entry is
unchanged; the second derives from saved CUDA/auto-tier runtime defaults with only
model directory/descriptor and exact ID changed. Existing context **65536** and
TTL **180** are retained. The second model declares max_position_embeddings=262144.
`setup_bridge.py --preview` passed the second mapping. No saved setup, native
model config or existing profile was overwritten; no install, PATH change,
weight conversion/copy or download. The second weight file is larger than GPU
VRAM; the native automatic residency planner remains in control.

## Experiment and tests

`switch_acceptance.py` reuses production Gateway/Controller/ProcessEngine and the
existing ownership/Windows memory observers. Exact unknown-ID load must return
404 without starting any process. Sequence:

1. Manual load A; complete a bounded 32-token SSE from A without another start.
2. Manual load B **without explicit prior unload**; complete SSE from B.
3. JIT request A **without explicit prior unload**; complete SSE from A.
4. Explicit final unload and listener/request cleanup.

Each native engine catalogue must expose only the selected exact ID, and every
SSE event must report that ID. Empty/terminal-only output does not pass. Each
selected model must have positive owned dedicated-GPU allocation. Every outgoing
creation identity must disappear before the next start is permitted. Record RAM/
WDDM and global GPU samples before and after each stop; keep missing counters null.
This observer enforces a fail-closed test boundary and does not replace the
production controller's own stop-before-load sequencing.

Four focused tests passed in **0.025 s**: real-file alias/ID discrimination,
exact SSE identity/output/completion checks, missing/false cleanup rejection and
occupied-port no-spawn. The GGUF unit fixtures test instrumentation only; no
fixture inference is counted as product acceptance. Unchanged earlier suites and
real acceptance cases were not redundantly repeated.

Replay only with two authorized installed distinct linked-GGUF model entries:

    python -m unittest -v test_switch_acceptance
    python switch_acceptance.py --config <private-two-model-profile> --first <exact-A> --second <exact-B> --receipt <new-private-preflight.json>
    python switch_acceptance.py --config <private-two-model-profile> --first <exact-A> --second <exact-B> --receipt <new-private-live.json> --run

Receipts are exclusive-create. Existing host startup timeout is 180 s per load;
stream observation is bounded at 240 s. No automatic retry, fake clock, injected
stall or unrelated-service termination. This is **API switching**, not GUI model
selection, generator-originated inference or supported native lifecycle integration.

## Original real sequence: incomplete, not PASS

Preflight exit **0**. Original live sequence exit **1**, `RuntimeError`, with
only the first phase complete. Original host receipt SHA-256:
`4be4f6d7a88db7cf5c620b09953c9e3ab61867e5d79617b533faf6d21d1dc250`.

A loaded in 7.343504 s and completed an exact-ID stream: 9 output fragments,
DONE plus finish evidence, first output 0.228687 s. This is a single stream, not
an overhead benchmark. A's old creation identities disappeared before B started.
B completed native readiness in 11.883670 s, with the real native CUDA expert
tier active, but the B stream failed the probe's output/identity/completion check.
No B phase was credited and the return-to-A request was not sent.

The original probe recorded only the exception class, so it cannot distinguish
which stream acceptance condition failed from that receipt alone. Do not infer a
native-engine defect or successful model selection solely from startup logs.
All owned identities disappeared; final controller unloaded, active=0, no fault,
TTL 180 and test ports closed.

| Original stop boundary | GPU-wide before (MiB) | After (MiB) | Owned survivors |
|---|---:|---:|---:|
| A before loading B | 8938 | 2203 | none |
| B after failed stream | 15604 | 1589 | none |

Before-run GPU usage was 2203 MiB. The final usage being lower is contextual
global usage, not negative model memory. No exclusive physical-byte accounting
or general Windows-descendant containment is claimed. WDDM/OS cache limitations
from R19 remain; missing process counters are null, not measured zero.

Added counters-only SSE diagnostics and `--diagnose-second`, which runs **only
B** and cannot satisfy the three-phase switching gate. No acceptance threshold
was weakened. Four affected tests passed again in 0.029 s, including nonprivate
diagnostic persistence on stream rejection. One bounded B-only diagnostic request
is separate from the failed sequence, not a replay counted toward convergence.
Before/after probe source hashes are retained in separate inventories.

## B-only diagnosis: empty completion reproduced

The diagnostic exited **1**, retained separately with original SHA-256
`4378240751095d54a89e80f34d068369ebf5967b9abde937f4368badbb01a8f5`.
Its replay is the live command above with `--diagnose-second` and a new receipt.
Actual stream counters:

    http_status=200
    sse_events=2
    model_mismatch=false
    error_event=false
    output_chunks=0
    finish=true
    done=true

Thus the second model returned a correctly identified, terminal **empty**
completion through the gateway on this public prompt/settings combination.
This distinguishes it from the identity-mismatch hypothesis without persisting
generated content. No full sequence retry was made. It does not yet isolate
whether model/tokenizer/chat-template/native generation or another component is
responsible: an otherwise identical direct-native diagnostic is still needed.
Do not patch the gateway to invent output, accept empty output as inference or
modify the installed owner engine without an originating-level diagnosis.

Diagnostic cleanup again confirmed no survivors, unloaded/no fault, drained
requests and both test ports free. GPU usage was 1598 MiB before, 1528 MiB after;
the lower contextual baseline differs from the original run, so no matched
cross-run benchmark or exact per-model GPU-byte attribution is claimed.

## Preservation, custody and gates

Fresh post-run creation-identity checks found no survivors from either attempt.
Native LM Studio postcheck: authenticated HTTP 200, 22 catalogue entries, zero
loaded instances. Ollama zero loaded; native listeners 1234/11434 remained while
test 8000/8001 were absent. Runtime-list hash remains
`d168ff6075aa23436ff2bea8619e9891dbaf5abb5b5b599dc0878d2328bcffe5`.
Private two-model profile and original native setup hashes were unchanged.
No GUI action, draft edit, persistent plugin installation or production merge.

Public: probe/tests, preparation/alias-refusal evidence, executed-source
inventories, test/preview logs, redacted preflight/failure/diagnostic receipts,
postchecks, selected native planner/HTTP lines and original custody hashes.
Private: original logs, profiles, actual model paths, installed native source and
weights, credentials. Unrelated compute PIDs were removed from stop receipts;
owned identities and unavailable counters retained. The earlier failing probe
source has a hash inventory but not an independently checked-out public historical
tree; final diagnostic source and unit replay are available. Full weight hashes
and installed source/binary equivalence remain unestablished.

G06/G08 **HOLD for real switching**: A->B process handover and cleanup observed,
but B produced no output and B->A was never attempted. Existing R16–R23 acceptance
remains scoped and unchanged. G09 native services/runtime preserved; prior native
inference regression retained. G00 source/method custody partial. G07/G13/G14/G15
and full G17/MVP remain **HOLD**. G10 exact identity and empty-output uncertainty
explicit; G11 display-name/weight identity and second-model output limits added;
G12 one original sequence plus one discriminating B-only request, no repeat-to-pass.
G16 pending exact GitHub changed-path readback and updated default index. This is
a recoverable **negative increment**, not product closure or convergence credit.

Ranked next work:
1. Compare the B empty completion directly against native Colibri using the same
   public prompt/settings. Identify tokenizer/template/EOS behavior before any
   originating-level change; preserve this failure. Do not download replacement
   weights, alias A as B or change acceptance to force success.
2. Requalify actual A/B/A switching only after the second model can emit output;
   safe tool calls remain an independent API frontier.
3. GUI inference/lifecycle needs an empty disposable chat and safe interaction
   window. Controlled LAN comparison and supported native catalogue/lifecycle
   integration remain open. Generator connectivity is not native runtime parity.
