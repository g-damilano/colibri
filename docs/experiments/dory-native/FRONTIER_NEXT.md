# Residual frontier: next minimum discriminators

## Current queue

**PAUSED by user request. No active task, compiler retry, GPU run, timing
campaign or automatic follow-up.** Backlog/reopen criteria below are archival
handoff only;resume requires an explicit user request.

NO_CHANGE is the deployment winner. E153 publishes the completed scoped
vctip-control review: no applicable documented per-build control established,
so M18 compilation/native work is parked. No unsupported flags, registry or
binary changes, grace increase, compiler retry or candidate timing.

Latest re-ranking and reopen conditions: `vctip-control-deferral.md`.
Practical diminishing-returns stop on this search branch: recent engineering
has produced qualification/tooling, not a new verified speedup. No automatic
follow-on experiment or evidence audit is queued. A retained serving/workload
audit (M13) is optional only when a new question makes it decision-relevant.
Unknown component fractions stay UNKNOWN. Tokenizer G1/output-buffer G0
retained, performance unaccepted; startup staging stays startup-only.
88tests/146subtests source-matched; NO_CHANGE. This is an engineering stop,
not measured engine/hardware convergence.

## Historical decision sequence (superseded by current queue)

Retained lifecycle mapping is now
complete (E139/E140),`prefix-lifecycle-eligibility.md`,26tests/43subtests,
32files/81diagnostics. No persistent invalid ownership window demonstrated:
normal misses follow re-save,reported reuse protects checkpoints,API misses
are unjoined. Actual duration/idle/completion/traffic evidence unknown.
Defer M16backend implementation/G1;checkedrelease ACKgap also remains.
Next re-rank other feasible frontier information;reopen only on new
decision-relevant owner/transition/idle evidence,not more timing or synthetic
hit-rate guesses. No new collection/telemetry campaign queued.

Current: single dual-counter diagnostic closed negative (E132/E133),
longworker1wall11.264468%>2%,rawcycles11.062746% co-moving,not cause proof.
Claims consumed,3workers cancelled;do not repeat or time selector.
Next re-rank non-timing/frontier evidence against engineering cost;
CPUtiming remains deferred and NO_CHANGE installed.
See `tokenizer-dual-diagnostic-live.md`.

Pre-release checkpoint: default-deny live controller CPUqualified54tests/159subtests,
pinned55files+5source overlay,atomic one-use campaign/worker guards.
Its then-next sole reference wall/cycle diagnostic is now closed negative
above;canonical claim consumed,no retry/candidate block or G2credit.
E130/E131, `tokenizer-live-controller.md`.

Current: dual-counter native/protocol CPUqualification passes46tests/
154subtests;realimage unrun,55-file seal. Reassess single reference-only
diagnostic value and separately activate/CPUqualify its live controller
fence if selected;current run() always denies. No old RRretry,selector
timing or G2control acceptance. E128/E129,
`tokenizer-dual-counter-qualification.md`.

Current: distinct wall/thread-cycle diagnostic proposal/offline CPUcontroller
qualified,39tests/122subtests. Next implement/CPUqualify reference-only native
dual-counter recorder and fail-stop Job path without tokenizer timings.
2080maxencodes/75s ceilings apply only to future separately assessed release;
proposal execution disabled,old design not retried,G2unqualified. E126/E127,
`tokenizer-cycle-diagnostic-proposal.md`.

Current: isolated native selector focused G1passes82cases/314IDcapacitypairs,
32tests/97subtests after immutable ownership/failure contract declaration.
Next distinct independent measurement-control design/CPUqualification
proposal before any G2release;failedCPUdesign not retried. No production
integration or timing authorization follows from parity. E123–E125,
`tokenizer-selector-g1.md`;NO_CHANGE remains installed.

Current: ordered first-byte G0model passes actual native order/hits/spans/
22complete IDcapacity pairs and adverse oracle cases,27tests/86subtests.
Next separately declare isolated native G1selector ownership/build/storage/
failure contract,then focused correctness only. No engine patch selected;
candidate timing stays blocked by failed controls. E121/E122,
`tokenizer-first-byte-model.md`. Operation-count reductions are not gains.

Current non-timing priority after actual allocation attribution:
H-ADDED-BYTE-FILTER ordered matching G0semantic model/adverse tests.
Long1053allocations/40275peak scratch vs5042949added comparisons;added table
starts only"<"/"[". These are logical counts,not measured time fractions.
Caller-workspace feasibility is conditional second;full-prompt cache lower.
See `tokenizer-ownership-attribution.md`;CPU/GPUtiming remains deferred.

CPUreference campaign now closed negative: `cpu-tokenizer-reference-live.md`.
Long worker2 RR7.497643% fails2%; no retry, no candidate timing/cache patch.
Next queue is non-timing attribution/eligibility evidence, not another warmup
search. Any future timing redesign needs distinct falsifiable information.

CPU recorder/protocol now qualified with synthetic native clock and Job
failures: `cpu-tokenizer-qpc-qualification.md`, 44tests/111subtests.
Real worker remains unrun. Next single sealed reference-only campaign;
stop invalid/noisy controls without retry. No candidate/cache timing.

Selected CPUtokenizer baseline preparation now passes untimed native/HF IDs
and capacities:`cpu-tokenization-preparation.md`. Future controls bind actual
22/1047token inputs;next native QPCrecorder CPUqualification,not a cache patch
or measurement run. No NR4route reopening or cross-scope control reuse.

Current re-rank after NR4reference noise:
`frontier-rerank-lifecycle-g0.md`. NO_CHANGEretained;selected next feasible
information test is baseline-only CPUtokenization,not another GPUcandidate.
Cold-init staging G0passed but is outside warm requests;no implementation
queued. Independent reference controls required before any candidate timing.
The original ranking below is historical and does not supersede this frontier.

Baseline for this decision: `64b62417d25d2ce6baa951cc91bbf3a657087b84`.
Requirement links: ROADMAP R1 preservation, R2 performance, R3 sequential DoE,
R4 identity, R6 deferred transfer, R9 incomplete convergence.
This is an admission plan, not a new speedup, GPU reservation or promotion.

## What changed in the model

`frontier-profile-scenarios.json` is a reproducible extraction of existing
`fast-combined-g4-acceptance-cupti.json`, not another benchmark.
Three traced and three untraced repetitions per block agree on output hashes.
The extractor rejects mismatched workloads, missing controls, overlapping
kernel sums and incomplete classification.

| Historical scope: loops4/per_loop/context256 | Decode8 tokens | Prefill64 tokens |
|---|---:|---:|
| Matrix / kernel duration | 74.99% | 76.31% |
| Matrix / traced elapsed ROI | 53.44% | 67.55% |
| Packed Q5 / traced elapsed ROI | 44.65% | 58.91% |
| Traced / untraced elapsed ratio | 1.1003 | 1.0240 |
| Conditional throughput change if matrix kernels become1.1× faster | +5.11% | +6.54% |
| Conditional throughput change if matrix kernels become1.2× faster | +9.78% | +12.69% |

These Amdahl scenarios keep every other serial contribution fixed. They are
neither forecasts nor hardware ceilings, and cannot be exported to HTTP or
long histories. “10% faster” here means1.1× rate, not10% less duration.
Trace perturbation is substantial, especially in decode. The28.74% uncovered
decode interval is **not** an exclusive/removable Python, host or HTTP budget.
Matrix and its Q5 subset overlap; never add their scenario gains.

Existing serial counter refresh already reduced instructions to31.1–37.0%
of the old implementation. Selected residual launches achieve34.38–70.70%
DRAM throughput. Prefill counters show high L2 hit rates and large shared
allocations. Neither establishes a uniform bandwidth or occupancy bottleneck.

## Pareto ranking: gain potential versus information/lifecycle cost

E152/M18 collector CPU-qualified and applied once;residual private MSVC
vctip.exe observed with held-handle generation/membership/disk identity.
85tests/139subtests. Next supported per-build toolchain control research,
explicit owner anchor,then justified repair before furthercompile. No guessing
flags/globalservices/grace sweep;strict buildgate failed,G1HOLD/NO_CHANGE.
`owned-job-identity-result.md`.

E151/M18 sealed compile-only adapter actualattempt:all3exits0,ownedJob1
afterfixedgrace=>FAIL.80tests/135subtests. Next CPU-qualify ownedJob
membership/generation/identity collector before compiler retry;no guessed
cause/grace search/cleanup waiver. Native four-worker router/pairing/device
admission remain HOLD;NO_CHANGE. `restore-sealed-compile-result.md`.

E150/M18 process recorder now separately observes leaf/parent/Job state on
4CPU fixtures;76tests/123subtests. Next compile-only sealed adapter (no
compiler retry yet) and native paired-role router/entrypoint identity review.
Disabled common-image topology fits4starts without changing E146;old
single-role design remains inadmissible. NO_CHANGE,no GPU/timing.
`restore-process-diagnostic.md`.

E149 latest M18:CUDA object production is not build acceptance;exit/Job gate
failed,7encoding matches diagnostic only.73tests/116subtests. Next separate
exitcode/ownedJob accounting before compiler retry,and resolve8-vs4 separate
role process conflict/instrumented reference seal before link/G1/admission.
No GPU/timing selected;NO_CHANGE. `prefix-restore-cuda-object-review.md`.

E148/M18 isolated native hook source+backend overlays sealed/CPU-exercised:
108assertions,68tests/116subtests. CUDAbuild/integration still HOLD.
Next settle instrumented paired-reference seal/controller envelope/process
budget/fault wiring,then compile/inspect instrumentation-only build before
device admission. Old backendpin intentionally unchanged;E146disabled.
NO_CHANGE/no candidate timing. `prefix-restore-native-hooks.md`.

E147/M18 disabled preflight verifier implemented/CPU-qualified,
`prefix-restore-preflight-qualification.md`,66tests/116subtests.
Native harness NOTqualified:next seal actual native hooks/build and checked
cleanup seams,then qualify observations/provider lease before G1selection.
Fixture receipt acceptance cannot release native work. NO_CHANGE;0GPU/timing.

E145/E146 M18 exact-image audit+disabled native G1plan complete,
`prefix-restore-launch-audit.md`. Prospective variant PDL0 on both paths;
PDL1visibility proof insufficient,installed mode unobserved. Next qualify
harness/pairing/ordinary-launch evidence/fault seams/admission before G1
selection. Do not repeat CPUinterval checks or closedtiming designs.
58tests/90subtests;0GPU/timing/serving,NO_CHANGE.

E144/M18 writer/stream/layout/failure mapping now complete,
`prefix-selective-restore-contract.md`,53tests/83subtests combined.
Next resolve exact launch/dependency variant and bound native correctness-only
plan (all mapped writers,restores,resaves,resize/cancel/faults) before G1
selection. FIFO CPU witnesses do not qualify PDL/CUDA. NO_CHANGE;no new
candidate timing or retry of closed controls.

E143/M18 latest distinct discriminator:valid-prefix selective ring restoration
(not reclamation),`prefix-selective-restore-g0.md`. Logical G0 passes7752
interval cases/200byte witnesses,42tests/78subtests combined. Before native
G1selection,map all ring writers/stream ordering and zero/one/twospan layouts
across repeats/cancel/batching/failures. Useful workload cost still unknown;
NO_CHANGE/no newtiming. Earlier completed CPU checks are not queued again.

E142/M17 selects and completes a distinct CPU-only output-buffer discriminator:
131072IDs,151byte per-vocab bound,891134payload bytes independently checked.
Reuse feasible at decoder/stdio storage boundary,but allocation cost unknown:
defer production/G1,retain NO_CHANGE. No new timing campaign or candidate
selected. See `output-buffer-g0.md`;closed exclusions below remain closed.

Latest ranking: `attention-scratch-g0.md` (E141) supersedes the historical
priority table below. The bounded CPU score-footprint discriminator rejects
static deletion/visible-only shrinking under current contracts,5tests/
15subtests. Only128KiB/state at context2048; no measured savings. NO_CHANGE
wins. Prefix reclamation excluded; failed timing designs remain closed.
No new GPU/serving/timing or backend implementation is selected.

Ranks are decisions, not fitted probabilities. Costs below are relative
engineering estimates, not measured development hours or transfer savings.
No numerical success likelihood is warranted by current evidence.

| Priority / hypothesis | Achievable benefit evidence | Uncertainty / lifecycle cost | Next decision |
|---|---|---|---|
| **1 information: H-SERVE-BOUNDARY**, native callback versus HTTP visible latency | Removable HTTP cost unknown; exclusive measured H could at most save H from latency L, ideal throughput ratio L/(L−H). No positive gain assumed | Low–medium instrumentation cost, no kernel change; prevents optimizing nonexistent transport overhead | Matched measurement below; no optimization yet |
| **1 implementation research: H-PACKED-LIVE**, stream codes near dot consumption | Q5 alone is44.65% of traced decode ROI; making only that subset1.1× faster gives conditional+4.23% decode/+5.66% prefill | Medium–high qualification cost on shared backend. Compiler may already optimize32-element `wv`; no local-memory spills observed | CPU liveness/generated-code availability audit first |
| **2 bounded alternative: H-Q6-ROLL**, reuse aligned neighbors in unaligned streams | Q6 approximately5.24% of first decode trace ROI;20% less Q6 duration gives only~1.06% conditional throughput gain | Low–medium coding cost but weak maximum useful budget; duplicate executed loads unproven | CPU word-address audit; reject if compiler already shares loads |
| **3 workload mechanism: H-PREFIX-ELIGIBILITY**, avoid repeated prefill | Existing repeated-prompt total~359.6→101.3ms per_loop, but only eligible full-prefix repeats; already installed-enabled | Actual agent hit frequency unknown; changing cache semantics is high risk | Record miss/hit status in the boundary experiment, not another flag sweep |
| **NO_CHANGE incumbent** | Qualified packed/radix/prefix/arena paths already retained | Zero implementation risk/cost | Keep until a new mechanism clears gates |
| QNS / broad point fusion / full-token graphs | QNS only exploratory small gain; other fusions risk serialization; graphs need289–481 mutable updates/token | High relative qualification or binding cost | Deferred, not the next GPU run |
| BF16 head arithmetic / grouping / occupancy-only row sharing | Head~94.18% DRAM; grouping and row sharing regress | Evidence against useful adjacent tuning | Closed absent a distinct hypothesis; do not repeat |

H-PACKED-LIVE source: `c/cuda_bd.cuh::bdf_decode_packed` materializes
`wv[32]`; `bd_gemv_f_body` subsequently consumes it across rows. Preserve each
row's `a/b/xa/xb` update order, scale/min expression, unit order and XOR tree.
No activation requantization, reassociation, row-sharing increase or new format.

H-Q6-ROLL source: `bd_ldu` combines two aligned words for a halfword-offset
four-byte read; Q6 blocks are210 bytes, alternating alignment. Each unaligned
eight-word stream has16 source-level references but9 distinct aligned words.
This is **not** proof of16 executed loads or excess DRAM traffic. Check all
eight unit positions, both alignments, final-row bounds and saved PTX/SASS
availability. If generated code is unavailable, leave the compiler question
unknown rather than claim a saving. These matrix hypotheses overlap.

## EXP-SERVE-BOUNDARY-001: smallest next GPU measurement, conditional

**Question:** is there a decision-relevant gap between native generation and
real HTTP-visible TTFT/total latency, and does eligible prefix reuse change it?
Not an off/on optimization grid and not complete-agent qualification.
The preparatory G0 is CPU-only: map both prompt/template paths, timer semantics
and existing prefix diagnostics; implement a bounded observer only.

### Matched design

1. Freeze one qualified binary/DLL pair, snapshot/tokenizer, original GGUF,
   loops4,per_loop,context2048, effective threads and all qualified flags
   including arena. QNS/grouped/tracing off. Record artifact hashes and actual
   loaded DLL/environment; flags alone do not establish dispatch.
2. Compare direct native `Engine.generate` and localhost
   `/v1/chat/completions` SSE, each in an isolated private process family.
   Require equal **rendered prompt bytes/token IDs**, not just equal user text.
   Use the same template/tool/thinking/stop policy and greedy sampler,
   output cap32, no hidden retry. Match RNG call history despite greedy control.
3. Blocks: short/long prompts near34/1314 actual rendered tokens; retain exact
   counts and hashes, do not pretend they are profiler histories32/1025.
   One untimed neutral warmup per process; verify target-prefix **miss**, then
   exact target repeat **hit**. Miss/hit is an ordered state transition,
   not a randomized causal cache contrast.
4. Two balanced adjacent path pairs per history: native→HTTP, then HTTP→native.
   Eight private process starts total;16 timed requests, at most512 generated
   tokens. Balance history-block order too. This is an initial screen only.
   Separate readiness/startup, warm-process prefix-cold, and eligible-hit results.
5. Capture request send, headers, first nonempty visible content, subsequent
   content events, finish and DONE. Native: ACCEPT, first nonempty callback,
   completion. Capture scheduler queue wait and existing engine-call/first-output
   timers. Correlate request IDs and process-local monotonic timestamps; do not
   subtract timestamps from unrelated clocks.
6. Store output/token-count/finish hashes and prefix result per request.
   An output-count mismatch invalidates the path contrast. Respect natural EOS;
   no model alteration to force32 tokens. Never treat headers or the initial
   empty role event as TTFT.

### Explicit stopping/admission rules

- **Safety:** current idle/ownership check, active=queued=0 and no competing GPU
  compute; normal installed handoff/restoration only if separately admitted.
  Do not benchmark the user-facing endpoint. Preserve auth privately. Observe
  GPU activity before warmup through completion with valid status/coverage.
  Stop on user activity; never kill/reconfigure unrelated LM Studio processes.
- **Hard gates:** abort on wrong identity, prompt/token/output/count/stop mismatch,
  unexpected cache result, queueing, missing timing events or competing work.
  Keep invalid data; do not call invalid runs regressions.
- **Budget:** initial eight starts/16 requests only; hard upper bound five GPU
  wall-minutes, no automatic retry. This is an execution cap, not a runtime
  forecast. Stop before expanding if preparation cannot guarantee matching.
- **Decision threshold, predeclared engineering policy:** if both paired path
  gaps for a given metric are below `max(2ms, 3% of native latency)` in both
  histories, close that *tested path/metric* provisionally and prioritize matrix
  research. Threshold is usefulness policy, not statistical significance.
  If the two contrasts disagree in sign or differ by more than the effect,
  label unresolved; do not select a favorable pair.
- If a gap exceeds that threshold consistently, first isolate its stage:
  formatting/tokenization, prefix, engine callback, filtering, serialization or
  client. A path difference is not automatically removable overhead. Permit
  at most one reversed confirmation block per affected history **only when**
  the result would change the next implementation decision. Confirmation needs
  a separate admission and budget; it cannot extend the initial cap automatically.
- Report medians/ranges, not p95/p99 or confidence intervals from two pairs.
  DATA/SSE chunks are not tokenizer tokens: label chunk intervals, not token
  ITL, unless explicit token-boundary evidence exists.
- Nucleus/full-sort or tools are later adverse blocks only if a visible gap
  warrants them. Do not repeat the qualified sampler factorial. Tool actionable
  latency requires first parsed tool event; raw DATA is insufficient.

### Timer exclusions verified by source review

`dory_serve.h` DONE throughput starts after prefill, not request entry.
`openai_server.py` first-output timer excludes queue wait and precedes
downstream filtering/client receipt. Initial SSE role event can precede
prefill. The event queue's50ms timeout is a wakeup bound, **not** an established
50ms/token delay. These are instrumentation traps, not optimization findings.

## Transfer, preservation and closure

Reuse the extractor and matching/timer rules as shared infrastructure.
Do not transfer Dory's percentages, K-format layout or head-normalization
equation. M01/M02/M12 recipient G0 must establish dispatch, original format,
geometry, strict arithmetic and compiler behavior before any candidate.
Serving/prefix recipes require recipient-specific cache eligibility and event
semantics. Campaigns remain deferred; measured search-cost savings and
prediction errors remain null.

Matched hardware ceilings, long-context traces, full-agent tools/TTFT and
recipient savings remain open. This increment ranks uncertainty and provides
the next bounded test; it does not claim convergence or authorize promotion.
