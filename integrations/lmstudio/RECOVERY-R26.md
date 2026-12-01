# R26 — native prompt contract and stop/filter isolation

Parent: `ebf665c1c148ad0a5cc6c8cf4774eebf571e984f`; default index:
`b06aed33eb6d78f0f4ff69107f05e98bc51a3481`. Remote heads were checked first.
Protected requirements and supplied v0.3 authority remain R13–R25. Standalone
canonical methodologies remain unavailable. Actual operations are installed
source inspection, byte-defined template comparison and a paired native prompt
experiment, not native named-method or independent/human acceptance.

## Actual offline finding

B is the existing Qwen3-30B-A3B-Instruct-2507 Q4 model, model_type `qwen3_moe`.
Imported the installed native server only for its actual `tune_chat_prompt`
rendering function; no offline engine start. Rendered the actual shipped
`tokenizer_config.json` template with existing Jinja2 **3.1.6** and the same public
single user message from `host_acceptance.body_for`.

The shipped generation cue ends with:

    <|im_start|>assistant\n

The installed native renderer produces that exact prompt **plus**:

    <think>\n\n</think>\n\n

The entire prompt comparison, not merely a suffix search, verified that this
extra thinking block is the only difference for the tested request.
`detect_chat_flavor("qwen36", B)` returns None, so `render_chat_for_arch` selects
the generic `render_chat_qwen`, which transcribes Qwen3.6's thinking contract.
The model's actual generation cue is not that contract. This is a demonstrated
native prompt-routing/rendering mismatch, not a bridge serialization issue.
It alone does not establish which token the engine sampled.

The native `stop_policy` for this chat defaults to im_end/im_start strings with
ignore_leading=false. Its reasoning/tool stream filters could also hide text, so
an empty chat completion is insufficient to identify the cause by itself.

## Discriminating experiment

New `prompt_contract_diagnostic.py` uses the unchanged existing native B profile,
one owned model load and **two bounded raw `/v1/completions` requests**:

1. Control: actual native-rendered prompt, including the extra thinking block.
2. Treatment: exact shipped-template prompt, without that block.

Same model, max_tokens=32, temperature=0/top_p=1; no stop/EOS override, token bias,
weight change, native patch or gateway. Raw completions bypass chat's implicit
stops and reasoning/tool output splitting. Thus recovery only under the shipped
cue would discriminate the prompt defect from chat-output filtering for this case.
The order is fixed and warm state can differ: this is not a performance comparison
or broad randomized model benchmark. No full switching retry.

Ten affected instrumentation cases passed in **0.029 s**, including three new
tests for exact-only prompt mismatch, counters-only result custody and occupied-
port no-spawn. Fixture successes are not real inference acceptance.

Replay with existing Jinja2 and the same authorized native/profile installation:

    python -m unittest -v test_prompt_contract_diagnostic test_direct_native_diagnostic test_switch_acceptance
    python prompt_contract_diagnostic.py --config <private-R24-profile> --model colibri-switch-qwen3-30b --receipt <new-private-offline.json>
    python prompt_contract_diagnostic.py --config <private-R24-profile> --model colibri-switch-qwen3-30b --receipt <new-private-pair.json> --run

Receipts are exclusive-create. Native startup is bounded by existing 180 seconds;
each raw request has a 90-second response timeout. No dependency install or PATH
change. Generated strings are counted then discarded, never persisted.

## Paired result: suffix-only hypothesis not established

Offline exit **0**; paired native execution exit **0**. Both requests returned
HTTP 200 with the exact model ID and terminal stop:

| Raw prompt case | Output bytes | Prompt tokens | Completion tokens |
|---|---:|---:|---:|
| Native-rendered control | 46 | 18 | 10 |
| Actual shipped template | 32 | 14 | 9 |

Both raw responses contained non-whitespace text. Thus removing the extra
thinking block is **not required for raw generation** in this experiment.
`prompt_suffix_causal_recovery=false` is retained; do not relabel the prompt
mismatch as a proven sole cause of R24/R25's empty chat output. The prompt
contract mismatch can still interact with chat filtering or other chat behavior.
No engine fix or switching retry is justified solely by this pair.

The original implementation discarded generated strings after counting them, so
it could not retrospectively simulate the chat filters on those responses.
Added a separate `--filter-check` mode: one bounded raw control request, then
apply the actual installed StopFilter and ThinkingStreamSplit in memory, recording
only byte counts, stop-marker offsets and stop-triggered state. No generated
text is persisted. This differentiates a leading-stop suppression from a rendering
or generation-only failure without a full switching or paired-experiment rerun.
Ten affected tests passed again in 0.030 s; source inventories distinguish the
paired implementation from the later filter instrumentation.

## Immediate empty-chat mechanism reproduced

The one filter-check request exited **0**. Original receipt SHA-256:
`f143e82e25b01709190811115f2ccbc52cabc968fa1b8d58aafe9d704e71da15`.
Actual native control generation again produced 46 bytes and 10 completion tokens.
Applying the actual installed chat filter classes to that response, in memory:

    raw_bytes=46
    <|im_start|> offset=0
    <|im_end|> offset=-1
    stop_triggered=true
    chat_content_bytes=0
    chat_reasoning_bytes=0

This identifies the immediate native chat failure mechanism: **leading role-marker
generation hits a strict implicit role-boundary stop before any text can be
emitted**. It is not an absence of model generation and does not require the
integration gateway. Installed `generation` passes `stop_filter.stopped` back to
the engine, so the live chat can terminate promptly rather than generate the
remaining raw text. The simulation used the full raw string in one feed; it does
not reproduce exact live DATA chunk timing, but the leading stop is decisive.

Root cause of the leading role echo remains open. Prompt mismatch is demonstrated,
but it has not been shown that the shipped prompt avoids the role marker under
chat filtering: original paired text was discarded, and the pair alone cannot
establish that fact. Do not fabricate an EOS-token diagnosis. The measured marker
is im_start in generated raw text; no terminal sampled EOS ID was captured.

No production fix was applied. Globally ignoring im_start would weaken a deliberate
turn-boundary guard and could leak role text or a following turn; the test does not
authorize that change. A safe originating-level repair must distinguish this
checkpoint's cue/leading-role behavior, retain later boundary stops, and revalidate
both content and reasoning/tool paths before switching acceptance. Installed owner
files were not edited or overwritten; no bridge workaround invents content.

## Cleanup, custody and gates

Paired original SHA-256:
`a73181bcfca438abdba166e77d8d6b9a5ecd4c224f6d091dfa9b6771868900bf`.
Every recorded owned creation identity from both live sessions disappeared;
fresh post-run checks also found none. Ports 8000/8001 closed. GPU-wide samples:

| Session | Before (MiB) | Loaded (MiB) | After (MiB) |
|---|---:|---:|---:|
| Paired prompt diagnosis | 1558 | 15511 | 1553 |
| Leading-stop filter check | 1553 | 15506 | 1536 |

These support scoped associated memory reclamation, not unique physical-byte
accounting or matched latency. Baselines vary; R19 WDDM/OS cache limits apply.
Missing counters remain unavailable, not measured zero.

Native postcheck: authenticated HTTP 200, 22 catalogue entries, zero loaded;
Ollama zero loaded; native listeners 1234/11434 remained. Runtime-list hash stayed
`d168ff6075aa23436ff2bea8619e9891dbaf5abb5b5b599dc0878d2328bcffe5`.
Native server, original saved setup and private two-model profile fingerprints
remained unchanged. No GUI or existing draft interaction.

Public: diagnostic source/tests, executed inventories, tests, redacted offline/
paired/filter receipts and postchecks. Private: original logs/receipts, native
installed source, model template/config/weights and credentials. Only public
protocol-marker offsets, hashes, counts and owned identities are retained; no
generated strings or private paths. Installed source is hash-custodied, not
asserted publicly recoverable or binary-identical. The earlier paired probe variant
has a separate hash inventory, not an independently checked-out historical tree.
Optional diagnostic dependencies were already installed: Jinja2 3.1.6 and
MarkupSafe 3.0.3, recorded separately; no production gateway dependency was added.

Replay filter mode by adding `--filter-check` to the live command with a fresh
receipt. Successful diagnostic exit is **not** successful chat/switching acceptance.
The actual raw inference cases remain diagnosis only.

G06/G08 switching and useful B chat remain **HOLD**. G09 native preservation
retained. G00 methods/installed-source custody partial; G07/G13/G14/G15 and full
G17/MVP remain **HOLD**. G10 suffix-only hypothesis rejected as unproven and
filter mechanism/limits explicit. G11 failure localized to leading-role/stop
interaction; G12 one paired and one discriminating single request, no
switching retry or synthetic product credit. G16 pending exact remote readback
and current default index. No product closure or artificial convergence.

Next: qualify a checkpoint-specific native leading-role/prompt-contract repair
in an isolated source environment, not by weakening global stops. First validate
actual chat output and preserved end-of-turn protection; only then retry A/B/A.
Safe tools, GUI (empty disposable chat needed), LAN comparison and supported native
catalogue/lifecycle integration remain independent open obligations.
