# Dory recovery roadmap

## Governing scope

**Current disposition: development paused by user request.** Verified tooling
and evidence retained on `feature/dory-native`;installed optimized engine and
rollback unchanged. No experimental promotion, upstream PR or automatic next
task. Remaining frontier is a handoff backlog,not an execution queue.

Later user-requested installed repair:`dory-console-window-fix.md`.
Only Windows Dory's process creation now suppresses its console, with45 tests/
55 subtests and a real installed-gateway CPU stand-in check. Native artifacts,
weights and shortcut unchanged; no model reload or throughput claim.

**Latest post-snapshot result:** QNS integrated G1 passes; small initial G2
remains exploratory and does not justify promotion. NO_CHANGE retained,
G3–G5 deferred. See`q-norm-scale-integrated-decision.md` for monitor failure
adjudication, preservation and decision-relevant reopen rules. Dominant packed
matrix residuals and real-serving/matched-reference ceilings remain open.

**Subsequent authorized deployment:** the user requested application of retained
advances to the existing experimental install. `installed-advancements-*`
receipts record the dedicated Dory runtime, original-file preservation,
native desktop failure/repair and successful installed/regression checks.
This is a later event than the recovered baseline below; it is not a transfer
campaign, a global kernel-default promotion or a convergence claim.
`RECOVERY_UPDATES.json` adds content-hashed post-snapshot receipts without
rewriting the frozen historical inventory or granting assurance-round credit.

This is a recovery and decision map, **not a new qualification or convergence
claim**. `RECOVERY_INDEX.json` separates a content-hashed chronological artifact
inventory from causal experiment families. Its coverage receipts define the
local directories, reachable Git refs, exclusions and review depth; “accessible”
does not mean all upstream work, unreachable Git objects or missing private runs.
Raw logs, private configuration, credentials, binaries and weights stay private.

Recovery baseline: `ab96adbff95aadfbdae20989ae599dfa5038c948`; production source
under `c/`, `colibri/`, `tests/`, `ui/`, `desktop/` is unchanged from the qualified
combined source at `1af3c5d5`. Historical reports retain their own source identity.
The installed correctness incumbent is unchanged by this recovery; existing
user temporary directories are read-only. No builds, GPU work, timings,
cross-model runs, commits or pushes are authorized by this document.

## Requirement traceability

Sources are the active user governance direction (U-current) and the preserved
written contracts below, not a claim to have recovered private conversation
history. Parent-owned PDL/CALR_ROUTE/RVR definitions supersede this routing map.

| ID | Source → governing requirement | Required output / evidence |
|---|---|---|
| R1 preservation | U-current; [README gates](README.md#gates-in-order), [precision policy](OPTIMIZATION_LEDGER.md#policy-and-evidence) → preserve original weights, recurrence, depth/context/cache, validated arithmetic, API/tools and installed reference | Per-family preservation scope in [index](RECOVERY_INDEX.json); [STATUS](STATUS.md), [installed scope](INSTALLED-INTEGRATION.md); no skipped or alternate-precision gate silently credited |
| R2 performance | U-current; [performance objective](PERFORMANCE.md#scope-and-preserved-reference) → useful verified end-to-end improvement, not fewer launches alone | [causal response model](CAUSAL_MODEL.md), [ledger decisions](OPTIMIZATION_LEDGER.md#experiment-decisions); paired trace-free workload results, separate TTFT/ITL/sampling/agent costs |
| R3 adaptive DoE | U-current; [sequential design](SEQUENTIAL_DOE.md) → predict, discriminate cheaply, update mechanism, stop losing candidates, confirm held-out | `experiments` in index; [hypothesis chain](CAUSAL_MODEL.md#hypothesis-chain-predictions-observations-revisions); conditional frontier below, not a fixed sweep |
| R4 proof | U-current; [progressive admission](OPTIMIZATION_LEDGER.md#progressive-admission) → identity/activation, numerical and independent-reference evidence before performance/promotion | Artifact hashes and chronology in index; explicit valid/invalid/unknown distinctions; E0–E5 aliases below |
| R5 publication | U-current; [publication audit](STATUS.md#publication-audit-and-provenance) → preserve negative history, publish curated evidence, audit before authorized publication, verify remote identity | This roadmap + index; [LANDSCAPE](LANDSCAPE.md), [TRANSFER_REGISTRY](TRANSFER_REGISTRY.json), ledger/frontier |
| R6 transfer defer | U-current; [reference map](OPTIMIZATION_LEDGER.md#reference-map) → investigate applicability but defer cross-model execution | Parent transfer registry: source claims ≠ local effects; no cross-model runs authorized |
| R7 representation | U-current; [routing dispositions](CALR_ROUTE.md), [primary procedure](DORY_OPTIMISATION.pdl.json) → add/reuse procedural views only for proven lifecycle value; keep data precision obligations under R1 | Explicit O0–O6 dispositions and unresolved external definitions; no invented canonical or streak compliance |
| R8 assurance streaks | U-current → CALR_ROUTE + RVR assurance, parent owns formal definitions and UNKNOWN policy | Parent PDL ledger must define eligibility, independence, reset and streak credit. This recovery assigns **no streak credits**, no derived streak lengths and no invented definitions |
| R9 convergence | U-current; [admission rules](CAUSAL_MODEL.md#admission-and-cancellation-rules) → close dimensions only with applicable evidence and residual alternatives/costs | Parent ledger/frontier; local rejections do not close matrix/attention/serving globally. Convergence and diminishing returns remain unproven |

## Gate aliases; no inflation

**E0 ≡ existing G0**, E1 ≡ G1, E2 ≡ G2, E3 ≡ G3, E4 ≡ G4,
E5 ≡ G5. These are aliases, not six additional stages or six additional passes.
The existing [G0–G5 requirements](OPTIMIZATION_LEDGER.md#progressive-admission)
remain authoritative. Earlier work predates that taxonomy: retrospective
classification is not evidence that historical G/E gates were actually executed.
Correctness, procedural completion, experimental validity, useful performance,
integration, regression and actual-default dispatch are separate predicates.

## Recovered causal landscape

Stable family IDs below resolve to full records and artifact references in the
index. Chronological artifact versions/commits are a separate inventory, not a
count of independent experiments. Predictions not recorded before execution are
labelled retrospective or unknown rather than reconstructed as preregistration.

| Families | Recovery / causal lesson | Decision |
|---|---|---|
| X-baseline-toolchain, X-baseline-regression | Missing LTO, stale compiler artifacts/FMA, environment/encoding/PID and fixture teardown failures preceded clean baselines | Repairs are not inference speedups; original failed logs remain private, digest-indexed |
| X-schema-link, X-cpu-initial, X-cpu-rounded, X-cpu-integer, X-cpu-norm | Initial mixed-arithmetic CPU comparison and three repair hypotheses failed; exact top-1 alone was insufficient | Do not relabel them successful or loosen their old thresholds |
| X-cpu-f32, X-state, X-cuda-offload | Controlled independent F32-weight graph qualifies native CPU/CUDA numerical scope, not NVIDIA's default Q8/BF16 activation path | Retain strict reference; distinguish non-bitwise numerical agreement |
| X-tokenizer, X-serving, X-tools | Pixtral/Tekken, registry/package, streaming and tool-template qualification required separate repairs | Text success is not tool or broad-agent qualification; timeout/setup failures preserved |
| X-installation, X-clients, X-publication | Installed lifecycle first failed; bounded rerun passed. Restricted OpenCode and text passed; OpenBot remains unverified. Initial publication permission failure was resolved | Preserve installation and private configuration; no new installation/publication action here |
| X-profiler, X-deferred-head, X-fresh-cuda | Coarse clocks/large-file build errors, inconclusive head-deferral timings and static-CRT control failures are distinct | Keep head work-count benefit separate from speed; shared CRT repair qualified separately |
| X-device-primitives, X-resident, X-batched-prefill, X-prefix | Exact primitives/residency, causal batching and prefix reuse reduce different costs | Retain qualified scope; last_loop remains serial for batching; protocol DATA latency ≠ HTTP/agent TTFT |
| X-row-count, X-global-input, X-input-sums, X-half-shared | Numerical passes but resource/locality hypotheses lose throughput; fewer registers/instructions or more active warps alone did not predict benefit | Rejected implementations archived; no nearby sweep without distinct mechanism |
| X-static-format, X-packed-prefill, X-batch-doe, X-serial-packed | Work-eliminating decode specialization improves specific same-build workloads; held-out cases reduce selection bias | Older static-format default qualified; newer packed/serial options retained **default off** |
| X-unbounded-attention, X-bounded-attention | Broad fusion loses long-context parallelism; bounded short-span version qualifies default with original fallback | Reject broad variant, retain bounded ≤64-position default; do not generalize short gains |
| X-f32-reference, X-memory-footprint, X-weight-arena, X-native-f32-policy | Numerical F32 reference suffered memory pressure; empty allocation ≠ initialized residency; arena saves ~378 MiB but not throughput | Strict admission guard and opt-in arena retained; unconstrained full reference still unknown |
| X-sampling-oracle, X-radix, X-native-factorial | Wrong-binary screen invalid; corrected CPU and actual native sampled-turn confirmation support full-sort radix benefit, not universal nucleus/agent benefit | Radix retained default off; no invented null result or multiplicative composition of isolated gains |
| X-grouped | G1 parity and G2 procedural `passed:true` coexist with short −6.64% / long −5.38% throughput | **Rejected at G2**, no G3–G5 credit; archived patch is not retained production code |
| X-counters, X-serial-counters, X-head-counters | Access denied then authorized; packed filter's first offset misaligned historical shapes; corrected eight-launch comparison supports work elimination; head near bandwidth limit | Misaligned sample invalid **for comparison**, not erased; counters are diagnostics, not end-to-end performance |
| X-reference-review, X-graphs, X-q-norm-scale | Reference applicability excludes many precision substitutions; full graphs need many mutable bindings; focused Q epilogue passed standalone G1 | Parent-controlled next admissions only; no source-review speedup credit |
| X-cache-compaction, X-loop-submit | Local source already avoids the proposed redundant depth histories and repeated loop-frame submissions | Close these specific applicability hypotheses; no local GPU null result invented |
| X-profile-primer, X-default-cpu-build, X-mandatory-glm, X-nominal-bounds | Separate measurement-harness, fresh dependency-free host, mandatory existing-family preservation and nominal arithmetic diagnostics | No inference speedup or cross-model transfer credit; repeat only applicable future gates when authorized |
| X-combined-g5 | Source-frozen combined G5 3070 tests plus 10 byte-identical supplements, 4040 subtests, 806 remaining skips | Scope-specific regression evidence, **not** default promotion or assurance streak credit |

## Conditional frontier and handoff

E153 parks M18native/compile work:review found no applicable documented scoped
control;no guessedenv/globalpolicy/binary removal/grace waiver or compile
retry.88tests/146subtests source-matched. NO_CHANGE wins deployment;practical
diminishing-returns stop,no automatic follow-on experiments/audits. A new
decision-relevant workload question may justify optional retained-evidence
review,not repeated prefix-window/timing checks. See
`vctip-control-deferral.md`;all native/performance gates remain unqualified.

E152 completes scoped collector qualification+capture:actualCPU owned/member
and nonmember fixtures;new compile0/0/0 with residual private MSVC vctip.exe
identified before verified cleanup. Strict build gate stillnegative.
85tests/139subtests. Next research supported per-build auxiliary-process
control and retain owner anchor before targeted repair/retry;no guessed flags,
global services or grace increase. G1unselected/NO_CHANGE.

E151 adapts recorder to sealed strict object-only command and observes
compiler0/wrapper0/bootstrap0 with1ownedJob member after grace;buildprocess
gate negative despite verified final cleanup.80tests/135subtests.
Next qualify ownedJob membership/generation/executable identity collection
before compiler retry;no process-name guessing or grace search.
Native router/pairing/admission HOLD,G1unselected,NO_CHANGE.

E150 separate process statuses qualified on4CPU fixtures,76tests/123subtests.
No compiler retry or retroactive cause inference. Four-worker paired-entry
proposal structurally fits unchanged cap,but router/identity contract not
native-qualified and old plan/pins unchanged. Next sealed compile-only recorder
adapter + paired-role router qualification before instrumented reference/
device admission/G1. NO_CHANGE/no candidate timing.

E149 CUDA object produced but process gate failed;seven selected kernel
encodings match only as offline diagnostic.73tests/116subtests. Native build/
pairing/admission HOLD;separate role design8starts exceeds sealed4. Before
another compile capture exit+ownedJob counts separately;resolve reviewed
instrumented reference/controller cap without silent budget increase.
NO_CHANGE/G1unselected/no timing.

E148 implements/seals isolated PDL0 native hooks+checked-cleanup overlays.
108CPU assertions/68tests+116subtests pass,not CUDAqualification. Newbackend
hash cannot satisfy oldDLLpin:next review instrumented paired-reference/
controller envelope/processbudget/fault wiring,then compile/inspect sealed
instrumentation-only backend before device admission. E146disabled,
G1unselected,NO_CHANGE,no candidate timing.

E147 implements disabled M18 receipt verifier:artifact bytes/pair,observed
ordinary-launch coverage,status-only faults,checked owned cleanup and full
initialized-pair lease coverage.66tests/116subtests combined. Native evidence
provenance absent=>HOLD,not native qualification. Next build/seal isolated
native hook and checked cleanup seams before device admission/G1selection;
no more fixture-only proof as substitute. NO_CHANGE/no candidate timing.

E145/E146 resolve retained-image dependency evidence and seal PDL0-only
correctness plan,not native execution. Four attention kernels lack waits;
implicit predecessor trigger does not prove PDLvisibility per CUDA13.2.
PDL1excluded/installed effective mode UNKNOWN. Next qualify sealed harness,
actual loaded pair,ordinary-launch receipt,error seams and device/memory
admission before G1selection.58tests/90subtests;no timing/retry/deploymentchange.

E144 advances M18 writer/ordering proof:source map+disabled span/failure
contract complete,53tests/83subtests combined,24paired queue scenarios/
96rounds. Headless enqueue position is not retirement;copy descriptors are
consumed by value/arguments but buffers remain pending users. Resolve exact
launch-mode dependencies and bounded native correctness plan before G1
selection;no candidate timing or repeat closed controls. NO_CHANGE.

E143/M18 re-rank selects valid-prefix selective ring restore,not reclamation.
CPU logical subset G0 passes7752interval cases/200byte witnesses;42tests/
78subtests combined. Current conservative dirty bit restores untouched rows;
position interval may permit fewer copy bytes,not a latency estimate. Next
proof is exhaustive writer/stream/event coverage and span-layout contract
before native implementation selection. G1unselected;NO_CHANGE,0newtiming.

E142/M17 distinct output-path buffer discriminator complete:single-token
decoder bound feasible,131072IDs/891134bytes/151byte capacity on exact serving
vocab. No implementation selection:allocation's useful latency fraction
unknown,NO_CHANGE.37tests/69subtests combined;0GPU/timing/serving. Future
candidate needs derived bound,private ownership,error/cancel/protocol proof;
do not transplant fixed151 or reopen failed timing designs.

E141 re-ranks remaining frontier against NO_CHANGE and rejects minimal
resident attention score deletion/shrink at G0: explicit scratch preservation,
full-capacity admission and coupled cache pitch,128KiB/state at context2048.
5tests/15subtests,80modeled cases;no candidate/GPU/timing selected.
`attention-scratch-g0.md`;do not reopen closed timing or prefix reclamation.

EXP-PREFIX-LIFECYCLE-EVIDENCE-001: bounded retained serving map32files/
81diagnostics,26tests/43subtests. Both prefill cancels preserve/reuse old
prefix;normal misses re-save in request order;API highwater not invalid
owner proof. Persistent invalid eligibility unestablished,checkedrelease
gap remains:defer M16backend implementation,no G1selected. Reopen only
with owner/valid-transition/idle/completion evidence,not benchmark repeats
or inferred traffic rates. NO_CHANGE;E139/E140.

EXP-PREFIX-RETIREMENT-CONTRACT-001: bounded CPUcontract/model passes
21tests/43subtests. Invalidation not completion,valid checkpoints never
reclaimed;failed/unknown cleanup quarantines,no rollback/retry. Current
void cc_free is not checked-release evidence;actual eligibility unknown,
so no native G1selected. Next accessible lifecycle eligibility mapping
before backend work;NO_CHANGE,oldtiming negatives retained. E136–E138.

EXP-PREFIX-RETENTION-G0-001: selected new memory-lifecycle uncertainty
after CPUtiming deferral. Actualprefix control flow on CPUdescriptors passes
8profiles/48stages,11tests/10subtests;short-save/miss retain long grown
ring reservations until explicitfree. No candidate/savings/GPUclaim.
Next bounded async-retirement/error/eligibility contract before any G1;
NO_CHANGE remains deployed,old diagnostics not repeated. E134/E135.

EXP-CPU-TOKENIZE-DUAL-LIVE-001: sole sealed diagnostic released once,
longworker1pair4 maxwall11.264468% fails2%;rawcycles11.062746% co-move.
3laterworkers cancelled,claim consumed,0candidate/GPU. Close negative,
defer CPUtiming;next non-timing/frontier rerank,no automatic warmup/control
search. G1selector correctness retained,not G2–G5. E132/E133.

EXP-CPU-TOKENIZE-LIVE-CONTROLLER-001: default-deny live controller passes
54tests/159subtests against pinned55files and qualified5source overlay.
Single-use claims/fail-stop/retention/budgets qualified with synthetic images.
Its then-next sole diagnostic release is now closed negative above;
no retries/candidate block/G2credit. E130/E131.

EXP-CPU-TOKENIZE-DUAL-CPU-001: sealed reference-only native recorder/
synthetic Job protocol CPUqualification passes46tests/154subtests.
Real QPC/thread-cycle image built/offline inspected,unexecuted;55-file seal.
Next reassess and separately fence/CPUqualify live diagnostic activation,
if selected;current helper always denies. No old-design retry,candidate
timing or G2acceptance follows. E128/E129.

EXP-CPU-TOKENIZE-CYCLES-DESIGN-001: sealed distinct reference-only QPC+
owned-thread raw-cycle diagnostic;offline model/controller39tests/122subtests
pass. Tests dissociation vs co-movement,not scheduling proof. New paired
unit does not qualify G2 even on success;2080maxencodes/75s,unchanged noise
limits. Next native dual-counter recorder/Job CPUqualification without
tokenizer timing. Execution disabled,no retry of old design. E126/E127.

EXP-CPU-TOKENIZE-SELECTOR-G1-001: contract declared,isolated native stable
bucket selector implemented;focused G1passes82cases/314IDcapacitypairs and
32tests/97subtests. Not production-dispatched;NO_CHANGE retained. Next
design-only distinct independent measurement controls before any G2release;
do not retry failed CPUdesign or relaxgates. Integration/G3–G5 undone.
E123–E125; `tokenizer-selector-g1.md`.

EXP-CPU-TOKENIZE-FIRSTBYTE-G0-001: ordered model applicability passes,
27tests/86subtests incl381exhaustive+128seeded modelcases and native frozen
order/6traces/22capacity pairs. Next separately scoped isolated native
correctness-only G1proposal with immutable selector build/storage/error
contract;no engine/default patch or timing. Count reductions are not gains.
CPUreference failures and NR4deferral unchanged. E121/E122.

EXP-CPU-TOKENIZE-OWNERSHIP-001: untimed actual allocation/site ownership
attribution passed24tests/83subtests. Long1053allocations/40275peak bytes,
5042949added-token comparisons; no retained scratch. All6frozen vectors/site
counts match opposite-order processes. New information priority: ordered
added-token first-byte G0semantic model (993entries start"<",7start"["),
then conditional caller-workspace feasibility;full-prompt memoization down.
No time ratios or bottleneck claim;failed CPUtiming and NR4 remain deferred.

EXP-CPU-TOKENIZE-REFERENCE-001 executed once: INVALID_REFERENCE_NOISE on
long worker2 quartet2 (7.497643% >2%); laterworkers cancelled,0candidate/GPU.
Defer CPUtiming; do not repeat sealed design or infer cache/usefulness from
invalid long block. Next only non-timing attribution/eligibility evidence or
separately justified redesign. NO_CHANGE retained. E117/E118.

EXP-CPU-TOKENIZE-QPC-001: recorder/protocol CPU qualification passes
44tests/111subtests; real QPC image built but unrun, 48-file seal verified.
Its then-next reference-only campaign is now closed negative above; no
candidate/cache implementation or NR4 reopening. E115/E116.

EXP-CPU-TOKENIZE-BASELINE-001 untimed prep passes:21tests/65subtests,34bound
files,6complete native/HFvectors and22capacity checks. Actual22/1047token
screening prompts;do not reuse historical34/1314labels. Independent CPUcontrol
plan sealed but disabled;next native QPCrecorder/Job/failure CPUqualification.
No candidate/cache/timings/GPU work. See`cpu-tokenization-preparation.md`.

Feasibility re-rank:`frontier-rerank-lifecycle-g0.md`;27CPUtests/66subtests.
217scale waits occur before READY,not warm requests;naive fenceelision fails
216buffers,immutable byte staging passes but adds3.797MiB scale-phase host
payload. Deprioritize cold-init implementation. Select baseline-only CPU
tokenization cost/identity discriminator;reference controls before candidate
timing. NR4route remains deferred/NO_CHANGE;no GPUwork.

Reference-only diagnostic completed:NOISE_UNRESOLVED. All4short/sustained
blocks fail2%maximum/1%median gates;48quartets retained,19maxviolations.
Defer fixed N1desktop eager/rotating route,cancel warmup-only search/candidate
timing. Reopen only for distinct predeclared control design/qualified conditions,
not retries. See`nr4-rr-noise-live.md`;no NR4effect or promotion.

Separate reference-only native worker/recorder/retained-parity/Job path now
CPUqualified61tests/96subtests;17file identity prepared,real-driver PE built
but not executed. See`nr4-rr-worker.md`. Next one sealed reference-only
diagnostic after explicit release/review,not candidate timing or oldG2retry.

Reference-only conditioning design CPU-validated35tests/48subtests:
`nr4-rr-noise-protocol.md`. Fixed4worker mirrored64/4096warmups,48RRquartets,
2%gate unchanged,all outcomes keep candidate timing disabled. No GPU run.
Next separate reference-only native/containment qualification,not oldG2retry.

G2desktop policy approved;first live RRcontrol invalidated by4.025% variation
against2%limit. No candidate timing or gain. Reuse code/assets/57CPUtests and
large-O N1parity;design a new predeclared control-only noise discriminator
before any more timing,not retry/relaxation of this closed campaign.
See`nr4-g2-desktop.md`. Authority resolved;measurement validity unresolved.

G2 protocol CPU preparation now passes11tests/13subtests;see
`nr4-performance-protocol.md`. Inventory shapes,NR1/RRcontrols,balanced order,
fixed noise/stopping rules and work caps specified. No live timing implementation
or approval;resolve desktop-coexistence measurement policy before GPU timing.

Residual88profile pairs completed;reuse all128manifest observations rather
than rerun. Numerical fixture frontier closes in declared desktop-tolerant
scope only. Next gate is a qualified G2 measurement/admission contract,
representative multirow benchmark+NR1controls and predeclared noise/replication
rules (`nr4-profile-residual.md`). No timing acceptance under unchanged strict
exclusion without qualified source or reviewed policy revision;no ETW rerun,
integration/default promotion or convergence claim.

Remaining cap/width family completed in bounded6generation campaign:
24newpairs pass, reuse16priorcases, all32listed boundaries now observed.
Next numerical frontier is exactly88untested regular-profile launchable pairs,
not another boundary/ETW screen. Preserve per-generation bounds, identities/
fail-stop and desktop-tolerant scope. Full-model/G2/installation separate;
no hardware throughput ceiling or convergence inferred.

E87–E89 boundary subset completed:16targets/2generations, both formats'
reject/NR1 and NR3/NR4 thresholds match, six numerical pairs bitwise equal.
Reuse16completed manifest cases (14numerical/2reject);112remain, including
intermediate cap transitions, width limits and shapes. Keep next numerical
scope bounded; no repeated screens, ETW search or performance inference.
Installed/default qualification and G2 remain separate.

Boundary subset of remaining StageB planned in E85/E86:8newpairs/16starts
across2eight-start generations. Both formats, expected reject/NR1 exact fit
and NR3 fallback/NR4 exact fit; same inputs within format isolate cap factor.
Await explicit scope approval. Then narrow guard/rejection-aware transport
tests, rebuild/code identities before launch. No automatic rest-of-corpus/
timing/installation authority.

StageA explicitly authorized and completed:004/083/031/068 pass bitwise,
including nonzero Q6 subnormal outputs. Reuse8total completed pairs;120original
pairs remain (116launchable/4rejects). Next numerical discriminator is missing
cap/width/row-tail/expected-reject coverage, separately scoped and authorized.
No automatic StageB30generation campaign, G2 or installed promotion.

StageA numerical expansion plan ready for user approval:004/083/031/068,
8targets only, desktop-tolerant/no timings. It targets missing dedicated zero/
subnormal patterns instead of repeating completed fixtures. StageB120pairs
remains separately deferred. Native guard/180byte bound cannot run StageA
unchanged; after approval, test stage-specific guard/288byte bound, rebuild
and re-extract code before launch. See`nr4-desktop-expansion-plan.md`.

User explicitly revised policy for one desktop-tolerant correctness-only
screen. It passed8targets/4pairs bitwise on actual GPU, not exclusive/fullG1/
performance qualification. Reuse this result for those exact cases/artifacts;
do not rerun or resume ETW search. Next decision-relevant step is separately
authorized remaining adverse/full-corpus correctness expansion with a declared
desktop-tolerant scope. Strict admission/G2/installed promotion remain deferred.

Alternative route E75/E76 evaluated against current gates: qualify enforced
whole-device exclusion on a dedicated headless host, not sampled idle.
Blocked on user environment choice/access and precise authority. Do not
provision, reboot, change driver/display, transfer code or spend autonomously.
Qualification and reviewed native wiring precede the existing4pair/8start
screen; no ETW search repetition or admission relaxation.

OS→ETW search branch now bounded/deferred: E73/E74 document pinned consumer
heuristics and WDDM/HAGS applicability, not a complete publication contract.
Do not queue another generic search/mock/collector. Reopen with authoritative
build/driver/mode-specific closure evidence or a separately reviewed alternate
experiment protocol/environment. No unilateral admission relaxation.

Authoritative per-engine old-buffer closure found; required OS→432 publication/
multi-producer rundown/cutoff bridge still open. User allows GPU use: actual
CUDA0/NVIDIA UUID+PCI/DXGI-LUID matching now verified, engine mapping not.
5 CPU tests/12 subtests pass; no inference/timing. See
`dxgkrnl-contract-and-authorized-identity.md`. Next source discriminator is
the missing OS/ETW bridge, not another general collector/mock.

TDH CPU discriminator completed (`tdh-schema-closure.md`):714/714 schemas
available,12 tests/8 subtests pass; rundown/final watermark not established.
Defer live collector implementation. Next useful evidence is an authoritative
provider/driver-scope closure contract/implementation, not another mock or
quiet-period heuristic. Native G1 and timings remain HOLD; NO_CHANGE retained.

Provider feasibility now source-audited (`provider-feasibility.md`): ETW is
conditional, not qualified; actual CUDA/Windows/NVML mapping unknown. Next
minimum CPU discriminator is TDH payload/version and rundown/fence research,
not another polling run or full collector implementation. No GPU queries/
captures authorized. Stock GPUView controller rejected; native HOLD retained.

NR4 CPU admission lifecycle prepared/verified49tests57subtests; exact linked
identity command planning reveals full256starts/minimum32eight-start
generations. Ranked a four-pair falsification screen ahead of full corpus.
See`nr4-g1-admission-integration.md`. Native HOLD unchanged; real interval
source/device mapping/owner authorization/wiring remain unresolved. NO_CHANGE.

NR4 native entry/offline final-code identity now passes:
`nr4-g1-native-entry-linked.md`.38 CPU tests/57 subtests, two strict EXE
links and fresh independent kernel/resource re-extraction pass, no worker
execution. Next unresolved gate is qualified ownership/interval provider and
reviewed admission/process wiring before any device G1. Retain NO_CHANGE.

NR4 process prep passes37 CPU tests/57 subtests; contained read-only extraction
of both existing DLLs reproduces code/resources. See`nr4-g1-process-adapter.md`.
Saved receipt integrity is not linked-worker attestation. Next CPU work:
native entry/offline linking plus fresh linked-code identity, preserving HOLD.
Device G1 still needs qualified ownership/interval integration; no timing yet.

NR4 runner prep:`nr4-g1-runner.md`. CPU identity/dispatch/finite/bitwise gates
implemented, native float routine prepared, no device execution.
Next: qualified owner/interval provider + reviewed process adapter/linked-code
identity; then focused device G1. Retain installed NO_CHANGE.

NR4 G1 preparation complete:128 CPU fixtures, byte/dispatch/manifest tests
pass; see`nr4-g1-fixtures-plan.md`. Next discriminator is reviewed device
fixture runner + authorized ownership, then complete-buffer bitwise G1.
No GPU correctness or timing credit is earned by input generation.

NR4 exact float-code cache now passes the isolated compile discriminator:
128→32 casts, unchanged allocated80/shared occupancy footprint and NR1/default
encoding controls. See`nr4-float-code-cache-compile-g0.md`; candidate not
installed/GPU-qualified. Next is conditional focused G1, not immediate timing.

Latest compiler audit (`packed-compiler-g0.md`) closes this Q6 rolling-load
proposal: actual SASS already performs it. Source-only32-register-removal
claims are unsupported. New distinct candidate is NR4 code-conversion reuse;
the next allowed discriminator is CPU compile inspection, not GPU timing.
Six tests/four subtests and7,296 address/reconstruction checks pass.

Monitor state/controller hooks are CPU-tested (85 tests/128 subtests), but
physical source/lease admission remains unresolved. See`serve-boundary-monitor.md`:
bounded probe timeout and incomplete WDDM interval evidence are HOLD, not a
performance result. Reopen only with qualified provider/exclusive window;
otherwise prioritize packed-code/compiler CPU G0 rather than repeated probes.

Controller/worker CPU plumbing now passes70 tests/102 subtests; see
`serve-boundary-controller.md`. Serving next gate narrows to qualified latched
activity/ownership monitor and exclusive lease before any native/HTTP GPU
measurement. Snapshot-idle is not exclusivity. No performance acceptance yet.

Serving CPU G0 now has tested boundary/prefix capture and actual-transport
prompt/settings parity; see`serve-boundary-g0.md`. Native GPU behavior and
HTTP latency remain unmeasured. Exclusive GPU ownership is not established,
so next work is guarded private-controller wiring or CPU matrix/compiler G0.

Current ranking and bounded experiment: **[FRONTIER_NEXT.md](FRONTIER_NEXT.md)**.
Historical snapshot chronology remains in`RECOVERY_INDEX.json`.

1. **Q norm/scale epilogue:** integrated actual-chain/full-model G1 now passes;
   initial small G2 remains exploratory. NO_CHANGE retained, G3–G5 deferred.
   See`q-norm-scale-integrated-decision.md`; do not repeat this correctness gate.
2. **Packed actual-default selector:** independent isolated candidate build is
   in progress per parent task context; **not promoted**. Accepted packed/serial/
   radix paths in main remain default off. Reused E/G evidence must establish
   applicability; selector-unset execution is a distinct proof obligation.
3. **Residual mechanisms:** packed-layer geometry/traffic, fixed point/norm
   boundaries and measured host/kernel gaps stay open. Full graph replay is
   not a cheap one-call claim; only the source-reviewed attention-island
   discriminator is a possible future admission. Grouped rejection stays closed.
   Existing trace extraction puts matrix time at53.44% of decode ROI, not75%
   of elapsed time. CPU packed-code liveness and Q6 aligned-word audits precede
   implementation; compiler elimination remains an adverse explanation.
4. **Representation/residency:** no unconstrained full-checkpoint F32 throughput
   reference; allocation estimates, empty arenas and zero-free pressure runs
   do not fill that gap. No precision/context/depth fallback.
5. **End-to-end and transfer:** cold/HTTP/full-agent latency, broader hardware,
   Linux/upstream/skipped configurations and compatible cross-model transfer
   remain explicit gaps. Next measurement is matched native/HTTP boundary
   decomposition at fixed qualified settings, not another sampler sweep.
   No cross-model runs are authorized.

Parent owns formal PDL, CALR_ROUTE/RVR, streak/reset/independence definitions,
LANDSCAPE, TRANSFER_REGISTRY and the governing ledger/frontier. Until supplied,
those formal fields are **UNKNOWN**. This roadmap supplies evidence routes and
unknowns, not substitute definitions. Recovery's content scans are not rerun
tests, independent replications, human code review or proof of remote equality.

## Coverage receipt

Snapshot receipts: **55 causal families; 4,819 filesystem text artifacts
(129,524,827 bytes), 1,879 unique SHA-256 digests**. Copies across worktrees are
not independent experiments. Of these, 237 are curated public artifacts and
4,582 have private contents/locators withheld. Pattern/citation retrieval links
associate 2,552 artifacts with families; 2,267 remain support/unclassified
inventory, **not silently treated as recovered causal experiments**.

Reachable Git recovery covers **59 commits, 314 Dory-related paths, 522
path/blob versions**, including 225 historical evidence paths and 317 unique
historical evidence blobs read/hashed. The explicit deletion search found no
deleted selected Dory paths in reachable history; this is not a claim about
unreachable or all-upstream history. There were no filesystem access errors;
23 dependency/Git trees were excluded. All 73 absolute evidence locators
discovered in parsed JSON existed at the check; this is not a check of every
possible implicit/relative dependency. Two selected filesystem files were not
strict JSON (one identified as a template/preset); neither is credited as a
failed or passing experiment. Source/test bodies are history-inventoried but
not exhaustively semantically reviewed.

See `RECOVERY_INDEX.json` → `coverage`, `scope`, `chronology`,
`history_artifacts`, `artifacts`, `gaps`. IDs are path-derived, never sorted
counters; raw-byte SHA-256 changes identify changed content without renumbering
the path. Git versions also retain canonical blob IDs. Private artifacts expose
only opaque path-derived locators, byte counts, digests and review status, not
raw content. Review depth distinguishes structural/keyword scans from semantic
family synthesis. Missing paths/objects and excluded dependency trees are
explicitly not reviewed. Generated recovery outputs themselves are excluded
from their own hash inventory to avoid self-reference.
