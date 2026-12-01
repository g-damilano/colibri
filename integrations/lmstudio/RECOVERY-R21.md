# R21 — real silent-prefill/native-reading cancellation

Parent: `a9a74dbb9b889f7500ecf98e103cc87db7e26d17`; default index:
`3a05baba94e47c1b3f8e12e1482b9f2dcfb12a12`. Both remote heads were rechecked,
and all R20 fingerprinted dependencies matched before work.
Keep protected requirements and explicit supplied v0.3 authority from R13–R20.
Canonical standalone named methods remain unavailable; actual operations are
source-defined phase recovery, a bounded discriminating host experiment, and
sequential same-model review. No native named-method execution, independent-agent
validation, human acceptance or artificial clean-convergence round.

## Phase authority and experimental design

Socket silence or gateway `generating` alone does not establish prefill. Read
the installed native `openai_server.py` dispatcher, `live_snapshot`, HTTP
`start_stream` and `qwen36.c` `q36_serve_start`:
- Native ACCEPT follows tokenization/context validation and precedes prompt
  processing. The Python dispatcher creates a live record with prompt-token
  count, tokens=0 and first=None.
- `/health.live` reports **reading** until the first DATA frame, then **writing**.
- SSE headers and the empty assistant-role event are committed after ACCEPT.
  A legacy first-DATA/DONE fallback also exists, so those headers alone are
  insufficient; native zero-token reading telemetry is additionally required.

Exact installed source hashes and procedure names are retained in
`evidence/R21/runner-sources.json`. Installed owner source is LOCAL_ONLY here;
do not infer engine-binary/source equivalence or immutable public recoverability
of modified installed source. The live HTTP/protocol observations are actual.
The qualified phase is **source-defined reading/prefill before first DATA**,
which includes prompt-state preparation. No particular GPU-kernel or layer
boundary is measured.

New `prefill_cancel_acceptance.py` reuses production Gateway/Controller/
ObservedEngine, R19 Windows memory telemetry and R20 allocation qualification.
It first manually loads the real model to exclude loading cancellation, records
ready/idle state, owned identities, positive GPU allocation and no active native
request. Then it submits one deterministic nonprivate 2048-record prompt with
max_tokens=32, temperature=0, top_p=1. No setting override, fake delay, blocked
readiness or clock substitution. Request observation is bounded at 30 seconds;
cleanup at 60 seconds. A missed/late/unsupported phase stays HOLD, not PASS.

Qualification requires native HTTP 200/status ok, exactly one reading record,
positive substantial prompt-token count, tokens=0, and an accepted SSE stream
with empty role only, no text/reasoning/tool output, errors or terminal marker.
At stop entry, cancellation must already be set, the active lease still held,
the controller unloading, and no native writing observed. A bounded reader must
drain. Existing fail-closed owned-process fallback is unchanged; no restart on
uncertain ownership. This is an API probe, not GUI inference or supervisor shutdown.

Seven focused instrumentation tests passed in 0.022 s: fragmented HTTP/SSE,
empty-role handling, text/reasoning/tools/terminal/error rejection, native-phase
discrimination, stop-origin validation, deterministic bounded input, port refusal
and preflight/receipt preservation. These are unit cases, not native acceptance.
The unchanged broader fixture suite was not redundantly replayed.

Replay only on an idle authorized host with adequate existing context:

    python -m unittest -v test_prefill_cancel_acceptance
    python prefill_cancel_acceptance.py --config <private-profile> --model <exact-ID> --receipt <new-private-preflight.json>
    python prefill_cancel_acceptance.py --config <private-profile> --model <exact-ID> --receipt <new-private-live.json> --run

The deterministic input is reproducible from source, 125044 UTF-8 bytes,
SHA-256 `762712fd8f3f7677d9670e21734c990cb8c393570475011525efa9655a0ba9b9`.
The host accepted **45093 prompt tokens** within its existing context. No model
download, duplicate weights, context increase or saved/native profile mutation.

## Actual single live result

Idle prerequisites were observed: native LM Studio/Ollama each zero loaded,
test ports 8000/8001 free, GPU-wide baseline 2200 MiB and utilization 0%.
Preflight exit **0**; one live experiment exit **0**, **PASS_SCOPED**.
Private original host receipt SHA-256:
`5bc8f83b1f24b7fc9b196dbacc4cabf66e1bcd6ca4c3309957e4d7fc258949ad`.

At disconnect, **0.157958 s** after request submission:
- Gateway controller generating, active=1, exact model ID, no fault.
- Native HTTP 200, status ok, one live **reading** record: elapsed/read 0.098 s,
  prompt_tokens=45093, **tokens=0**.
- Client HTTP 200/SSE, one empty assistant-role event, **0 output fragments**,
  no terminal marker and no error.

Owned stop entered **0.014114 s** after disconnect. The cancellation event was
set and the controller was unloading while retaining active=1. A second native
snapshot still reported **reading**, read_s=0.114, prompt_tokens=45093, tokens=0.
Thus this was not inferred from quiet networking, model startup or a later decode.

Unloaded was observed **5.416010 s** after disconnect, including process/health/
memory observation overhead. Reader and request handlers drained. Both recorded
owned creation identities disappeared; original stop observer and fresh post-run
identity check found no survivors. Controller cleanup true, no fault, active=0,
TTL still 180; test ports closed.

### Native acknowledgement discovered; policy unchanged

The actual native log reports that the client left while the engine was reading
the prompt, followed by **engine stopped 0.9 s after the cancel; slot free**.
`evidence/R21/native-cancel-ack.log` contains only these two reviewed nonprivate
lines; original log hash/custody is separate. The installed source emits that
terminal report on the cancellation acknowledgement path.

This establishes an observed native frontend/engine terminal cancellation report
for this case. It does **not** mean the gateway waited for a machine-readable
acknowledgement, retained the warm model, or supports safe native-ack cancellation
in every phase. Gateway behavior remained conservative owned-tree termination.
Do not infer a new cancellation contract or change lease ownership from logs alone.

### Memory evidence

| Phase | GPU-wide used (MiB) | Owned engine WDDM dedicated (MiB) |
|---|---:|---:|
| Before load | 2200 | no engine |
| Preloaded/ready | 8841 | 6641.558594 |
| Before actual tree termination | 11853 | 9654.347656 |
| After cleanup | 2200 | owned identity absent, not measured zero |

Engine working set before termination: 8526.031250 MiB. The launcher had about
51 MiB working set and no dedicated-GPU sample, retained as unavailable. Both
identities were absent afterward. GPU-wide usage returned exactly to baseline.
This supports scoped process-associated RAM/VRAM reclamation for the observed
silent-prefill cancellation. Allocations continued while pre-stop telemetry ran,
so neither the sample nor 5.416 s is an uninstrumented cancellation benchmark.
R19's WDDM shared-allocation/private-physical-byte and OS cache limitations apply.
No fabricated zero, cache flush or general exclusive physical accounting claim.

## Preservation, custody and gates

Native postcheck: authenticated HTTP 200, catalogue 22, loaded instances 0.
Ollama loaded count 0; native listeners 1234/11434 remained, test 8000/8001 absent.
Runtime-list hash remained
`d168ff6075aa23436ff2bea8619e9891dbaf5abb5b5b599dc0878d2328bcffe5`.
The parent verified the private profile's fingerprint unchanged. No GUI actions
or existing draft changes; no production deployment or native engine edits.

Public: probe/tests, executed-source hashes, actual redacted preflight/live
receipts/postchecks, test log and selected native acknowledgement evidence.
Private: original host/native logs, installed owner source, actual profile,
model paths and credentials. Unrelated compute PIDs and hardware/system payloads
are omitted; owned identities, native numeric phase fields and all missing-counter
information are retained. No generated text or private conversations uploaded.
No actual failure was invented: the single host run passed. Unit negative cases
are explicitly fixtures; historical R14/R15 failures remain retained.

G06/G08 PASS_SCOPED for this native-reading/silent-prefill API abort and observed
owned-memory release; H08 API analogue only, not LM Studio GUI H08 acceptance.
G09 native services/runtime preserved, previous actual native regression retained.
G00 canonical methods/installed-source custody partial; G07/G13/G14/G15 and full
G17 remain HOLD. G10 native phase and observer limits explicit; G11 cancellation
phase/acknowledgement knowledge expanded; G12 one real attempt and focused tests.
G16 pending exact readback and current default index. No full parity claim.

Ranked frontier:
1. Real decode cancellation, real switching, safe tools and active shutdown with
   identity/memory evidence; no extrapolation from this reading-phase result.
2. Evaluate a bounded machine-readable native-ack confirmation contract before
   attempting warm-model retention on abort. Preserve fail-closed fallback.
3. Empty disposable chat/interaction window before GUI inference/settings/
   lifecycle/aborts; preserve the draft. Controlled LAN comparator remains open.
4. Supported native catalogue/control integration and all remaining G17 source/
   methodology/product obligations; generator connectivity is not native parity.
