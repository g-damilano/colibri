# R20 — real Colibri cancellation during loading

Parent: `51e79a63d2259240ee98d4003722306fa1a0f20f`; default index:
`90799c87180657d75a3279fbc561bdf64815f33b`. Both heads were rechecked before
and after this experiment. Keep R13–R19 protected requirements and exact supplied
v0.3 recovery/persistence authority. Canonical standalone named methods remain
unavailable; no native method execution, independent-agent review, human acceptance
or clean convergence is claimed. Actual work is a bounded discriminating host
experiment with sequential same-model source/evidence review.

## Scope and safety

User explicitly requested real loading cancellation and owned memory release,
with GUI held. Native LM Studio/Ollama had zero loaded models; test ports
8000/8001 were free; GPU utilization was 0%, baseline usage 2200 MiB.
Reused the existing private single-model profile unchanged, including TTL 180.
No native setting, PATH, model weights, services or existing chat/draft changed.
No install, download, production merge or deployment.

`loading_cancel_acceptance.py` reuses production Gateway/Controller/ProcessEngine
through the existing ObservedEngine host observer, plus R19 memory telemetry.
It sends one fixed bounded chat request, observes the real spawned root and
native child, requires actual positive identity-qualified GPU allocation, then
disconnects only while the controller is still loading. No artificial load delay,
blocked readiness return, fake inference, replacement clock or request replay.

Acceptance is conservative: if gateway readiness or response bytes are observed
before disconnect, the phase cannot pass as loading. It also rejects a spontaneous
startup failure as a cancellation pass by requiring cancellation already observed
at stop entry, a loading state, and nonnegative entry time after disconnect.
Cleanup uses the existing owned Windows taskkill-tree fallback; this is **not**
native Colibri cancellation acknowledgement or graceful model interruption.
The test waits for confirmed cleanup and does not restart on a fault.

Read-only preflight and exclusive-create receipts are provided. Five focused
unit cases passed in 0.014 s, covering phase discrimination, positive owned GPU
evidence, failure-versus-abort discrimination, occupied-port refusal and
preflight/receipt preservation. They validate instrumentation only, not product
acceptance. Eight source hashes and actual Python/platform identity are retained
in `evidence/R20/runner-sources.json`. Runtime gateway/lifecycle source was unchanged.

Replay on an authorized idle host:

    python -m unittest -v test_loading_cancel_acceptance
    python loading_cancel_acceptance.py --config <private-profile> --model <exact-ID> --receipt <new-private-preflight.json>
    python loading_cancel_acceptance.py --config <private-profile> --model <exact-ID> --receipt <new-private-live.json> --run

## Actual observed result

Preflight exit **0**. Single live experiment exit **0**, **PASS_SCOPED**.
Actual private receipt SHA-256:
`8213148044bcaed2a21793e947ae9f568f451d0145cf6785cc3f9965e9cf310d`.
Public derivative: `evidence/R20/loading-live-redacted.json`.

- At 2.285242 s, both real owned identities existed, but no dedicated-GPU
  counter was yet available for the engine. This missing observation remains
  null in the receipt, not rewritten as zero or accepted as allocation proof.
- At 4.651231 s, native child dedicated memory was 2919.531250 MiB and its
  working set 8001.898438 MiB. The experiment then confirmed the loading window.
- Disconnected at **4.748233 s** since request submission. Controller:
  loading, active=0, exact target ID, TTL 180, no fault. Gateway had not observed
  successful readiness; no response bytes were available on the client socket.
- Owned-stop function entered **0.061376 s** after disconnect with cancellation
  already set, controller still loading and no successful readiness observed.
  That interval was captured before observer I/O; the stop row's UTC `at` was
  recorded after its first process snapshot. Do not derive entry latency from
  those UTC strings as though they were simultaneous observations.
- Controller reached unloaded **5.666568 s** after disconnect. This includes
  multiple process/GPU observations and termination, not uninstrumented latency.
- No gateway-completed engine start or generating state was observed. This does
  not assert the native child could never progress during observer delays.
- Two test-owned creation identities disappeared. Original stop observer and a
  fresh post-run identity check both found no survivors. Request handlers drained.
- Controller cleanup true; final state unloaded; test ports free; no cleanup fault.

### Memory reclamation and observer effects

The engine continued allocating while the pre-stop observer collected evidence:
before the actual process-tree stop, its dedicated counter was **6641.558594 MiB**
(6964178944 bytes), and GPU-wide usage was **8841 MiB**. The child can continue
initialization until process termination; do not claim instant allocation cessation
at the client's abort or use this probe as an unbiased cancellation benchmark.

After cleanup, both owned identities were absent and GPU-wide usage was
**2200 MiB**, exactly matching the before-load sample. Owned working-set/dedicated
values after exit are null because the processes are absent, not fabricated zeros.
This supports scoped process-associated RAM/VRAM reclamation for this observed
loading cancellation, beyond mere listener closure. R19's WDDM sharing/physical
accounting limitations still apply; OS cache persistence is not a cleanup failure
and no file-cache flush was performed.

## Preservation, custody and gates

Authenticated native LM Studio postcheck: HTTP 200, 22 catalogue entries, zero
loaded instances. Ollama loaded count 0; listeners 1234/11434 remained while
8000/8001 were absent. Native runtime-list hash still
`d168ff6075aa23436ff2bea8619e9891dbaf5abb5b5b599dc0878d2328bcffe5`.
Parent fingerprint check confirmed the private profile was unchanged.

Private profile, raw native logs/receipts and credential file remain RESTRICTED.
Public derivatives remove unrelated compute PIDs and retain all test-owned
identities, phase timings, missing counters and original receipt hashes. No model
paths, keys, private chat, credentials or generated text are published.
No real-host failure was manufactured: the actual run passed. Negative instrument
cases are unit fixtures; the early missing counter is retained as an observation.
Prior R14/R15 failures remain unchanged and discoverable.

G06/G08 PASS_SCOPED for actual API loading-disconnect cancellation and the observed
owned-memory cleanup; H07 API analogue only, **not LM Studio GUI H07 acceptance**.
G09 native services/runtime preserved; existing native inference result retained.
G00 canonical-method scope partial; G07/G13/G14/G15 and full G17 remain HOLD.
G10 phase qualification and observer effects explicit; G11 loading-cancellation
uncertainty reduced; G12 one live attempt, five focused unit cases, no duplicate
broad suite or benchmark. G16 pending exact GitHub readback and default index.
Snapshots may miss short-lived/reparented descendants; this case is not a general
Windows containment proof or acceptance of prefill/decode/active-shutdown paths.

## Ranked next frontier

1. Real silent-prefill and decode cancellation with discriminated phases and
   owned process/memory evidence; do not relabel loading success as those cases.
2. Real two-model switching, safe tools and active service/supervisor shutdown.
3. Empty disposable LM Studio chat/interaction window before any GUI input;
   verify actual settings, inference, lifecycle controls and aborts without
   overwriting the existing draft.
4. Controlled preserved-LAN-generator comparison and supported native catalogue/
   lifecycle mechanism. Full native-equivalent convenience is still unproven.
5. Close only declared scopes with G16/G17; no production deployment or parity
   claim from API connectivity.
