# R18 — native LM Studio inference regression and exact-instance cleanup

Parent: `f0090e9ef7964e5e8c6e278d83669c509c4ec630`, rechecked remotely.
Default index at start: `082e2847fc1e132de70d7b190efc3c940246ae80`.
Continue the protected requirements, v0.3 explicit orchestration and canonical
method limitations in R13–R17. This is scoped native API regression evidence,
not GUI acceptance, matched Colibri benchmarking or native-runtime registration.
Sequential same-model review, not independent-agent or human validation.

## Preconditions and design

No native models were loaded (`lms ps` and authenticated catalogue inspection).
Test ports 8000/8001 were absent; native service 1234 remained available.
Initial GPU sample: 2472 MiB used, 4% utilization. No Colibri gateway/plugin
session or unrelated model/service was stopped to run this test.

Selected the smallest existing Qwen3-architecture LLM from the actual local
catalogue: GGUF Q4_K_M, 4669552000 bytes. The actual key remains restricted; a
SHA-256 fingerprint and architecture/quantization/size identify the receipt scope.
This fingerprint is not a hash of the weight file; no exact weight-content
verification is claimed. No download, import, conversion or duplicate weights.
Avoided treating smaller models with different architectures as interchangeable
native compatibility evidence.

New `native_regression.py` creates a unique identifier with `lms load <exact-key>
--identifier <unique-id> --yes`, makes two fixed short, bounded streaming requests
to the native authenticated OpenAI endpoint, and unloads **only** that identifier.
It refuses admission if any native instance is already loaded, requires a fresh
receipt, and records no generated text, token, raw CLI output or model paths.
It never uses `unload --all`, changes runtime selection or supplies load-setting
overrides. CLI load errors/timeouts remain failures; no failed operation is
silently retried. Receipt cleanup is an instance/catalogue check, not an exclusive
physical-VRAM assertion. The unique identifier limits cleanup to this experiment.

Replay (requires the authorized idle local host, existing exact model key and
private credential file; do not paste credentials into the command):

    python -m unittest -v test_native_regression
    python native_regression.py --model <exact-native-key> --lms <installed-lms> --key-file <private-key-file> --receipt <new-private-preflight.json>
    python native_regression.py --model <exact-native-key> --lms <installed-lms> --key-file <private-key-file> --receipt <new-private-live.json> --run

## Actual execution

Preflight and live runner both returned **0**. Six focused runner tests passed:
exact instance-ID handling, valid SSE metrics without private text, missing
terminal refusal, error-event refusal, existing-model non-eviction and
receipt-overwrite refusal. Original integration source/tests were not changed;
the unchanged broad fixture suite was not redundantly rerun.

`evidence/R18/native-live-redacted.json` is an actual host derivative:
- Load elapsed: **59.963012 s**, using existing native defaults.
- Native first stream: first output **0.138686 s**, total **0.288736 s**.
- Native warm stream: first output **0.086399 s**, total **0.216705 s**.
- Both streams produced nonempty output and confirmed finish plus `[DONE]`.
- Unique test instance absent after unload; total loaded instances **0**.
- Catalogue count **22 → 22**.
- Native runtime-listing SHA-256 unchanged:
  `d168ff6075aa23436ff2bea8619e9891dbaf5abb5b5b599dc0878d2328bcffe5`.

The inherited instance configuration reported context 262144, batch 2048,
parallel 4, flash attention and GPU KV offload enabled. These were observed
defaults, not overrides supplied by the runner. Runtime-list equality is narrower
than proving every private configuration byte unchanged; no such broader claim.
Native and Colibri test models/settings differ, so do not compare R18 timings
with R16 as engine or transport superiority evidence.

Fresh `lms ps`: no loaded models. Listeners 1234/11434 remained while test
8000/8001 remained absent. A native llama-server worker observed during the run
was absent afterward; no forced process termination was used. Final global GPU
sample: 2159 MiB, 4% utilization. Per-process dedicated-usage counters are available
on this host (65 valid samples in a later capability check), but no during-load
attributed series was captured. An initial quiet counter query was inconclusive;
do not treat an empty result as zero memory. This run does **not** close the
Colibri physical-VRAM or active-shutdown gates.

## LAN comparator custody recovered, comparison not performed

The installed `fiditenemini` plugin directory is empty. Official installed
`lms clone cyberjack/lan-inference-endpoint <new-private-directory>` succeeded.
Downloaded manifest identifies owner `cyberjack`, name `lan-inference-endpoint`,
revision **2**; nine source/package files are fingerprinted in
`evidence/R18/lan-comparator-source.json`. Package declares ISC license and SDK
1.4.0. Source ownership remains separate. No persistent installation, dependency
resolution, build, runtime registration or product comparison of this comparator
occurred in R18. Exact snapshot is LOCAL_ONLY; future immutable Hub retrieval
has not been independently verified. Do not count a mutable source page as an
immutable source checkpoint.

Actual source observations: it logs response chunks, wires abort only after
awaiting completion response headers, and omits explicit max_tokens/temperature/
top_p. Future tests must use nonprivate disposable conversations, preserve the
no-change comparator and distinguish unmatched settings from controlled overhead
comparisons. These are source findings, not executed comparator failures.

## Custody, gates and required next action

Public: runnable native regression source, six unit tests, focused test log,
redacted native preflight/live receipts and comparator source-hash inventory.
Private: credential file, actual native model key, raw host receipts and downloaded
comparator snapshot. Public receipts link original hashes and omit credentials,
paths, inference text and unrelated process data. No secret was uploaded.

G09 PASS_SCOPED now includes actual native load, streaming reuse and exact-instance
unload with unchanged runtime listing, rather than only service availability.
G06/G08 pass for that declared scope. G00 standalone methods partial;
G07/G13/G14/G15/full G17 remain HOLD. G10 observed live evidence separated from
unit fixtures; G11 native-regression and comparator-custody uncertainty reduced;
G12 reused native defaults/installed CLI and bounded requests, no broad benchmark.
G16 pending exact GitHub readback and updated default index; no clean convergence.

The R17 draft-protection hold is not resolved by a generic continuation directive.
No GUI prompt, existing draft or chat content was changed in R18. Required user
step: open an empty disposable LM Studio chat and confirm an interaction window
without concurrent input. Then test actual GUI inference/settings, full 180-second
expiry, switching, phase-specific interruption/tools/active shutdown and native
versus generator lifecycle controls. Preserve attributable-VRAM and LAN-comparison
holds until their actual experiments pass.
