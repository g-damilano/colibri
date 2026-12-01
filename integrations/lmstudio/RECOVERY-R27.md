# R27 — isolated checkpoint-specific native leading-role repair

Parent: `002641620e2900abaffeeb4d7be341694109a390`; default index:
`dff9649d4757d66c1f90b6a5ec9fbc723bdc09b4`. Remote heads were checked first.
Protected requirements and supplied v0.3 authority remain R13–R26. Canonical
standalone methods remain unavailable. Actual operations are a bounded native
filter repair, fragmented regression checks and staged real qualification,
not native named-method or independent/human acceptance.

## Repair boundary and activation

R26 established that B's leading role marker triggers the strict native chat
stop before content appears. Do not globally ignore leading stops or strip
arbitrary roles. New `native_leading_role_repair.py` composes the original native
StopFilter with a bounded guard. It consumes **one exact**
`<|im_start|>assistant\n` header at offset zero, if present, then feeds all
remaining bytes to the unchanged strict filter.

Other roles, partial/malformed headers, whitespace before a header and ordinary
text are not suppressed. A repeated header and later im_start/im_end still stop
through the original filter. A header without following content is not accepted
as useful generation. No forced output, replay, fake token or acceptance change.

Activation requires exact SHA-256 matches for the installed native server and
B's actual config/tokenizer config. A process-local policy marker applies the
guard only to simple chat bodies with default role stops. Explicit client stops,
tools/functions, reasoning controls, logprobs, template kwargs and raw completions
retain the original behavior. This narrow candidate does not qualify those paths.
Token-offset/logprob maps are not remapped; logprobs requests are excluded.

`native_repair_launcher.py` imports the fingerprinted native module, installs the
guard **in that process only**, then delegates the original loopback `coli serve`
arguments via runpy. It uses the same installed engine, weights, environment,
CUDA auto-tier and context. This is an explicit experimental native-server shim,
not an upstream native fix, persistent installation or gateway stream rewrite.
Installed owner files are not edited, copied over or overwritten.

Created a new private R27 two-model profile from the R24 profile. A's entry is
unchanged; only B's argv invokes the isolated loader. The original profiles and
saved setup remain untouched. No weight copy/download, PATH change or reinstall.

## Regression and reproduction

Nine affected tests passed in **0.389 s**: five repair tests plus four unchanged
switch-probe tests. Tests cover every header fragment width, single-only
suppression, partial/other-role/offset refusal, eligibility exclusions,
fingerprint-failure no-mutation and preserved later boundaries using the
repository's actual StopFilter. A separate check used the actual installed
native StopFilter: **46 fragmented-boundary cases passed** for both later role
stops. These are synthetic regression cases, not native inference acceptance.
Installed and repository native source identities are separately fingerprinted.

Replay only with the authorized original B checkpoint and an idle host:

    python -m unittest -v test_native_leading_role_repair test_switch_acceptance

In a **new private profile**, transform only B's original argv:

    [python, coli, *serve_args]
    -> [python, native_repair_launcher.py, "--native-launcher", coli, "--", *serve_args]

Use absolute paths to existing files. Preserve all serve args, model ID, model
directory, environment and cwd. Do not modify A or the original saved profile.
The loader fails closed on a different native/model fingerprint.

First qualify direct real chat against the retained R24 negative reference:

    python direct_native_diagnostic.py --config <new-private-R27-profile> --first colibri-host-mvp --second colibri-switch-qwen3-30b --reference evidence/R24/switch-diagnostic-redacted.json --receipt <new-private-chat.json> --run

Only after actual nonempty, exact-ID completed chat and confirmed cleanup:

    python switch_acceptance.py --config <new-private-R27-profile> --first colibri-host-mvp --second colibri-switch-qwen3-30b --receipt <new-private-switch.json> --run

Do not overwrite receipts. Existing startup/stream bounds and fail-closed owned
cleanup remain. The parent executes the switching stage only when repaired chat
has positive output and cleanup, not merely a successful loader registration.

## First real repaired-chat attempt

Preflight exit **0**. The first repaired-chat diagnostic also exited **0**, but
that means diagnostic execution and owned cleanup succeeded, not product recovery.
The stream still had HTTP 200, matching model ID, finish/DONE and **zero output**.
The conditional parent therefore **did not retry switching**. No successful
repair or switching credit is assigned.

The native loader's checkpoint guard reported activation. Added counters-only
policy/guard decision telemetry to distinguish eligibility rejection from a
nonmatching leading header without recording generated text or widening the rule.
One further bounded B-only diagnostic uses that telemetry. The unchanged safety
rule and nine affected tests passed again in 0.041 s; separate source/test
inventories preserve the original candidate and instrumented variant.

## Telemetry and originating prompt correction

The instrumented request remained empty. Actual telemetry:

    native_guard_policy_eligible=true
    native_guard_decision=different_role_header
    header_suppressed=false
    strict_stop_triggered=true

Thus the initial assistant-only guard was eligible but correctly refused a
nonmatching role header. It is not a demonstrated safe fix for B and was not
widened to consume other roles. Its failed receipt is retained independently.

Added a second bounded change at the separately demonstrated native prompt
contract mismatch: `single_user_prompt` renders the **actual shipped bare
assistant cue** only for one text user turn, thinking off, no tools/audio,
ordinary generation cue. Other render shapes retain the original native renderer.
The same checkpoint fingerprint guard protects this process-local override.
The exact-assistant-only filter rule is unchanged; it still cannot swallow user/
system/unknown roles or later boundaries.

Ten affected tests passed in **0.050 s**. Five varied public inputs, including
whitespace, multiline and Unicode, were compared byte-for-byte with the actual
shipped Jinja template: all **5 passed**. This is offline prompt-contract
revalidation, not real chat acceptance. The pre-existing Jinja2/MarkupSafe
diagnostic dependencies and R26 version/custody limits remain.

The staged parent tests this corrected-cue native candidate once; A/B/A remains
conditional on a useful completed direct chat and confirmed cleanup. No original
failure is overwritten, and no source or weights in the installed owner tree
are modified. Separate source hashes identify all three candidate variants.

## Corrected-cue real result and conditional switching

The corrected-cue direct chat exited **0** and returned **9 generated fragments**
in 11 SSE events, exact model ID, HTTP 200, finish/DONE and no error. Original
receipt SHA-256:
`d0adf936631c00ecd67df6545e516450fee192980f2530adc7d580bf6ffe9e80`.
The actual native telemetry reported `shipped-single-user-cue`,
`header_suppressed=false`, `strict_stop_triggered=false`. Thus this successful
case did **not** depend on suppressing a role header; the originating prompt
contract correction restored useful chat output. This does not prove the
assistant-header guard is necessary or qualify all prompts/history shapes.

Only after that result and confirmed cleanup, one actual API A/B/A sequence ran:
exit **0**, **PASS_SCOPED**. Original switching receipt SHA-256:
`2c8d91bd5439db696e2ab7e09188d2f4bc5753ff5153a6eda2c55659d9a2fd35`.

| Stage | Selection | Output fragments | Exact native/SSE ID | Finish/DONE |
|---|---|---:|---|---|
| A: Qwen3.5-9B Q6 | Manual | 9 | yes | yes |
| B: Qwen3-30B-A3B Q4 | Manual switch | 9 | yes | yes |
| A: Qwen3.5-9B Q6 | JIT switch back | 9 | yes | yes |

Exactly three engine starts occurred in A/B/A order. Unknown-ID load returned
404 without starting a model. The first manual A/B streams reused their loaded
process without extra starts. The return-to-A stream itself initiated the switch;
no explicit prior unload was substituted for either switching transition.

Every outgoing recorded creation identity disappeared **before** the next load.
Final explicit unload succeeded, request handlers drained and controller ended
unloaded/active=0/no fault, TTL **180**. All six switching-owned identities were
absent; a fresh post-run check again found none.

GPU-wide stop-boundary evidence:

| Outgoing model | Before stop (MiB) | After stop / before next start (MiB) |
|---|---:|---:|
| First A | 8271 | 1536 |
| B | 15567 | 1536 |
| Returned A | 8271 | 1536 |

Baseline/final GPU-wide use both **1536 MiB**. Each live model had positive owned
WDDM dedicated allocation; process working-set/counter evidence is in the receipt.
Unavailable counters remain null, not zero. These observations qualify associated
process/memory reclamation for this sequence, not exclusive physical accounting,
OS cache eviction or general Windows descendant containment. R19 limits remain.
JIT first output includes stop/load/telemetry; no matched overhead benchmark.

## Preservation, custody and gate decision

All recorded identities from both failed candidates and both successful sessions
were absent on fresh checks. Test ports 8000/8001 closed; native 1234/11434 remained.
Authenticated native LM Studio postcheck: HTTP 200, 22 catalogue entries, zero
loaded instances; Ollama zero loaded. Runtime-list hash stayed
`d168ff6075aa23436ff2bea8619e9891dbaf5abb5b5b599dc0878d2328bcffe5`.
Installed native server, saved setup, base private profile and experimental
profile fingerprints all remained unchanged. No GUI/draft action.

Public: isolated native shim/loader and tests, actual template equivalence,
fragmented-boundary checks, distinct candidate inventories, preflight/failure/
telemetry/success receipts, selected nonprivate native logs and postchecks.
Private: full logs/receipts, profiles, paths, credentials, installed native
source and weights. Unrelated compute PIDs removed; owned identities and numeric
metrics retained. No generated strings uploaded. Earlier candidate source states
have hash inventories, not independently checked-out historical public trees.
Installed source/binary equivalence and full weight hashes remain unestablished.

G06/G08 **PASS_SCOPED** for one repaired single-user/default-settings API A/B/A
sequence and its cleanup. H07 remains API analogue, not GUI switching acceptance.
G09 native services/runtime preservation retained; earlier native inference
regression remains scoped, not rerun. G00 method/installed-source custody partial;
G07/G13/G14/G15 and full G17/MVP remain **HOLD**. G10 failed header-only hypothesis
and actual cue recovery distinguished. G11 native model-specific cue requirement
expanded. G12 staged attempts retained and no switching before useful chat.
G16 pending exact GitHub changed-path readback and current default index.
This experimental profile is not a persistent supported native integration.

Ranked frontier:
1. Generalize the demonstrated **native prompt-contract** correction through a
   supported model-aware native path, not hardcoded deployment of this host shim.
   Qualify history, settings, reasoning and tool paths; consider removing the
   unused header guard only with affected revalidation. Do not assume it caused
   the successful result or globally weaken role stops.
2. Safe actual tools and generator-originated model/settings behavior remain
   unqualified. GUI requires an empty disposable chat and safe interaction window.
3. Controlled LAN comparison, supported native catalogue/lifecycle integration
   and all remaining G17 custody/replay/product obligations remain open.
   Generator connectivity and one API switching sequence are not full parity.
