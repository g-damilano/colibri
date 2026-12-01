# R22 — real decode-cancellation and owned-memory release

Parent: `a039ee59c00d745231869c10d430d6ec0c50001f`; default index:
`81362946ccef33ecbcb15186e18090297511de27`. Remote heads and all nine R21
fingerprinted dependencies were verified before work; heads rechecked afterward.
Protected requirements and supplied v0.3 authority remain R13–R21. Canonical
standalone methodologies remain unavailable; actual operations are bounded
phase discrimination, source/test reuse and sequential same-model review, not
native named-method execution or independent/human acceptance.

## Smallest affected change

Extended the existing R21 probe with `--phase decode` rather than duplicating its
reader, observer and cleanup implementation. Default `prefill` behavior and its
original deterministic input remain. Production Gateway/Controller/engine code
was not changed. Twelve affected unit cases passed in 0.012 s: seven retained
prefill cases plus five decode cases covering dual native/client evidence, terminal/
error refusal, cancellation/lease validation, bounded public input and unsupported
phase refusal. R21's real prefill receipt remains immutable; it was not rerun or
silently credited to a new live round.

Decode requires native HTTP 200/status ok, exactly one **writing** live record,
at least four native output tokens, and generated fragments received by the
client on a nonterminal, error-free SSE stream. Gateway `generating` alone,
quiet sockets, completed responses or native progress without client output do
not pass. Stop entry must follow disconnect, observe cancellation and retain
the exclusive active lease. A cleared native live list can follow a fast
acknowledgement; a contradictory reading record cannot pass.

Source-defined phase authority is R21's installed native dispatcher/live_snapshot:
writing follows DATA. Both installed source fingerprints were checked unchanged
after R22. Installed owner source custody/engine-binary equivalence limitations
remain explicit; no new native runtime, SDK installation, engine or weight rewrite.

Replay on an authorized idle host:

    python -m unittest -v test_prefill_cancel_acceptance test_decode_cancel_acceptance
    python prefill_cancel_acceptance.py --phase decode --config <private-profile> --model <exact-ID> --receipt <new-private-preflight.json>
    python prefill_cancel_acceptance.py --phase decode --config <private-profile> --model <exact-ID> --receipt <new-private-live.json> --run

## Actual one-attempt experiment

Native LM Studio/Ollama had zero loaded models; test ports were free; GPU
utilization was 0%. Reused the private existing single-model profile unchanged,
including TTL 180. Preloaded the real model to exclude loading. Submitted a short,
nonprivate request for a numbered household-object list, bounded at 512 output
tokens, temperature 0/top_p 1. Input: 120 UTF-8 bytes, SHA-256
`0173cb4b76ccc38d286630c06a24cf0a5f6c2b3498e5ef91a448d81fb319b5d3`.
This deliberately differs from the long R21 prefill input and is not a matched
performance comparison. No inference stalls, artificial clocks or output delays.

Read-only preflight exit **0**; one live attempt exit **0**, **PASS_SCOPED**.
Original private host receipt SHA-256:
`bf42c9033a6cde9b34531ea92afc1d714c20a9d8703c5c10bcedf5291c0b4501`.

At disconnect, **0.310525 s** after submission:
- Gateway generating, active=1, exact model ID, no fault.
- Native HTTP 200/status ok, **writing**, prompt_tokens=37, **tokens=6**.
- Native elapsed 0.293 s, prompt-read duration 0.164 s.
- Client HTTP 200/SSE, **6 generated fragments**, no terminal marker or error.

Owned stop entered **0.006181 s** after disconnect with cancellation already set,
controller unloading and active=1. The immediate native snapshot was healthy
with an empty live list. The reviewed native log independently reports that the
client left while the engine was generating and that the engine stopped **0.0 s**
after cancel, at its one-decimal logging precision. Do not interpret this as a
measured zero latency. Selected nonprivate lines and original-log hash are retained.

Unloaded was observed **5.528303 s** after disconnect, including native health,
process/memory observations and termination. Reader and request handlers drained.
Both owned creation identities disappeared; original stop observer and a fresh
post-run check found no survivors. Final active=0, no fault, TTL=180; test ports
8000/8001 closed. No normal completion was relabelled as an abort.

The gateway still used conservative owned-process termination. Native
acknowledgement evidence does not prove a machine-readable gateway confirmation
contract, safe warm retention, GUI cancellation or active service shutdown.

## Memory and native preservation

| Phase | GPU-wide used (MiB) | Owned engine dedicated counter (MiB) |
|---|---:|---:|
| Before loading | 2199 | no engine |
| Preloaded | 8836 | 6641.558594 |
| Before actual owned-tree stop | 8930 | 6735.585938 |
| After cleanup | 2195 | owned identity absent, not measured zero |

Engine working set before termination: 7494.320313 MiB. Both owned processes
were absent afterward; missing launcher dedicated-memory samples remain null.
Global GPU usage returned within 4 MiB of baseline. This supports scoped
process-associated RAM/VRAM reclamation for the observed decode abort, not unique
private physical-byte accounting or general Windows descendant containment.
Telemetry overhead means 5.528 s is not uninstrumented cancellation latency.
R19 WDDM-sharing/OS-cache limits remain; no cache flush or native setting changes.

Postcheck: authenticated LM Studio HTTP 200, 22 catalogue entries, zero loaded
instances; Ollama zero loaded; native service listeners 1234/11434 preserved.
Runtime-list hash remains
`d168ff6075aa23436ff2bea8619e9891dbaf5abb5b5b599dc0878d2328bcffe5`.
The parent confirmed the private profile unchanged. No GUI action or draft edit.

## Custody, gates and ranked frontier

Public: shared probe change, decode unit tests, affected test log, source inventory,
actual redacted preflight/live receipts, postchecks and selected native ack evidence.
Private: original logs/receipts, native installed source, profile, credential file
and model paths. Unrelated compute PIDs are removed; owned identities, numeric
native phase/output evidence and unavailable-counter information remain. Generated
content is not recorded. There was no real-host failure to fabricate; unit negative
cases are fixtures and all earlier failure evidence remains unchanged.

G06/G08 PASS_SCOPED for actual decode API cancellation and observed cleanup;
H08 API analogue only, not GUI H08. G09 native services/runtime preserved, prior
native inference result retained. G00 methodology/installed source limits partial;
G07/G13/G14/G15 and full G17 remain HOLD. G10 both phase/output channels and
acknowledgement limits explicit; G11 decode uncertainty reduced; G12 reused R21
capacity, one live attempt and only affected tests. G16 pending exact GitHub
readback and current default index. No full parity or clean-convergence credit.

Next: real two-model switching, safe tool calls and active gateway/supervisor
shutdown with owned-identity/memory evidence. Evaluate a qualified native-ack
contract before changing warm-retention policy. GUI work still requires an empty
disposable chat/interaction window; preserve the existing draft. Controlled LAN
comparison and supported native catalogue/lifecycle integration remain open.
No production merge, persistent deployment or unrelated service eviction.
