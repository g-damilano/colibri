# R25 — direct-native isolation of B's empty completion

Parent: `54b6e844e860830a83b2127fef6622055e135067`; default index:
`1c309a7f7ea47869c9f6c3b597b3ebca667fbb7c`. Remote heads were checked first.
Keep protected requirements and supplied v0.3 authority from R13–R24.
Canonical standalone methods remain unavailable. Actual operations are one
discriminating direct/native comparison, static source inspection and sequential
same-model review, not native named-method or independent/human acceptance.

## Design and source continuity

R24 B returned an empty completed stream through the gateway. Do not change
switching acceptance, download replacements or rerun A/B/A before isolating it.
New `direct_native_diagnostic.py` starts **only** the same owned native B using
the unchanged private R24 profile and existing ProcessEngine/ObservedEngine.
There is no Gateway, Controller or LM Studio generator on the request path;
port 8001 stays free. The same unchanged `body_for` and `exact_stream` functions
send/parse the request directly on native port 8000.

All nine R24 executed dependency hashes matched before this increment. Eleven
executed source hashes are retained in `evidence/R25/sources.json`. The three new
instrumentation tests plus four R24 tests passed: **7 in 0.030 s**. They test
complete-empty discrimination, reference identity and occupied-port refusal;
fixtures are not product inference. No unchanged SDK/full-suite replay.

Existing B is Qwen3-30B-A3B Q4, exact ID `colibri-switch-qwen3-30b`, distinct from
the established A Qwen3.5-9B. Saved CUDA/auto-tier/context 65536 and request
max_tokens=32, temperature=0, top_p=1, stream=true are unchanged. Same public prompt
and JSON serialization, request body SHA-256:
`bbf29b622185906d42f6628a0d7e90458d8c6ddcc573afa3cd1bdc7881ccccf9`.
The retained R24 diagnostic did not hash request bytes, so equivalence is based
on unchanged function/config source identity, not a retroactively measured wire hash.

Replay on an idle authorized host with existing model/profile/weights:

    python -m unittest -v test_direct_native_diagnostic test_switch_acceptance
    python direct_native_diagnostic.py --config <private-R24-profile> --first colibri-host-mvp --second colibri-switch-qwen3-30b --reference evidence/R24/switch-diagnostic-redacted.json --receipt <new-private-preflight.json>
    python direct_native_diagnostic.py --config <private-R24-profile> --first colibri-host-mvp --second colibri-switch-qwen3-30b --reference evidence/R24/switch-diagnostic-redacted.json --receipt <new-private-live.json> --run

Receipts are exclusive-create. Existing startup bound 180 s and stream bound
240 s remain. No model/config mutation, engine edit, artificial stall, native
service eviction, GUI action or persistent deployment.

## Actual result: negative product behavior reproduced without bridge

Read-only preflight exit **0**; one direct-native live request exit **0**.
Here exit zero means **diagnostic execution/cleanup succeeded**, NOT inference,
switching or MVP acceptance. Original live receipt SHA-256:
`e11073bbfea6e562b82b37bfb921cd692ba491f5e6aff236b810e612fe0425b4`.

| Evidence | Retained R24 gateway | R25 direct native |
|---|---:|---:|
| HTTP status | 200 | 200 |
| SSE events | 2 | 2 |
| Generated fragments | **0** | **0** |
| Finish / DONE | true / true | true / true |
| Model mismatch / SSE error | false / false | false / false |

Comparison: **EMPTY_COMPLETION_REPRODUCED_WITHOUT_GATEWAY**.
Native catalogue exposed only the exact requested B ID. Port 8001 remained free.
This proves the bridge is **not necessary to reproduce** the empty completion.
It narrows the fault boundary to the native server/model stack under these inputs;
it does not identify a sampled EOS token or establish a specific tokenizer,
template, weight or native numerical defect. No switching retry or speculative fix.

Read-only installed-source/config inspection is in `static-authority.json`.
Generation EOS IDs 151645/151643 agree with tokenizer im_end/endoftext marker IDs.
That excludes a simple static ID disagreement in those files, not a runtime
correctness defect. Installed qwen36 `serve_one_turn` checks EOS before emitting
DATA, so early EOS is a possible empty-stream path, not a measured explanation.
The tokenizer template lacks the native qwen3-coder heuristic marker; this also
is not proof of a template bug. Source/binary equivalence remains unestablished.

## Cleanup and preservation

Both recorded owned creation identities disappeared; original and fresh post-run
checks found no survivors. Engine memory counters before/after are retained;
absent identities/counters are not reported as measured zero. GPU-wide usage:
**1528 MiB baseline → 15481 MiB loaded → 1528 MiB after cleanup**.
Ports 8000/8001 closed; native 1234/11434 remained. This is scoped associated
process/memory reclamation, not unique physical-byte accounting, general Windows
containment or an unbiased performance benchmark. R19 WDDM/cache limits apply.

Native LM Studio postcheck: HTTP 200, 22 catalogue entries, zero loaded; Ollama
zero loaded. Runtime-list hash stayed
`d168ff6075aa23436ff2bea8619e9891dbaf5abb5b5b599dc0878d2328bcffe5`.
Original saved setup and private two-model profile hashes remained unchanged.

Public: source/tests, executed inventories, test log, redacted preflight/live
receipts, static authority hashes and postchecks. Private: original logs/receipts,
profiles, credentials, model paths/weights and installed native source. Unrelated
compute PIDs removed; owned identities, counters and unavailable readings retained.
No generated text or private chats collected. Full weight hashes remain unavailable.

G06/G08 switching and useful B inference remain **HOLD**. G09 native preservation
retained. G00 methodology/source custody partial; G07/G13/G14/G15 and full G17/MVP
remain **HOLD**. G10 native boundary vs root-cause uncertainty explicit; G11 bridge
necessity question resolved for this case; G12 one bounded direct request, no
repeat-to-pass. G16 pending exact remote readback and current default index.
This is a recoverable diagnostic increment, not product closure.

Next: inspect native prompt rendering/stop/filtering against this model's actual
template, then capture bounded native sampled-token/terminal metadata if needed,
without modifying installed owner files or exposing content. Repair only a
demonstrated originating defect before retrying switching. Safe tools remain
independent work; GUI needs an empty disposable chat/interaction window, and LAN
comparison plus supported native catalogue/lifecycle integration remain open.
