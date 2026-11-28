# Parallel convergence coordination

## Common baseline and ownership

Validated shared revision: **`6b2aa2fb291ac47f486240e76bf2cf6378d6e8af`**.
Remote branch equality was verified with `git ls-remote`. It includes the
qualified default backend evidence, opt-in packed arena and current-default
matrix counters. No PR; installed runtime/authentication remain untouched.

Worktrees are source-only; no model copies. Parent integrates explicit patches
incrementally after G0/G1 review. Children neither commit/push nor start GPU,
server or compiler jobs without admission. Main owns shared ledger/publication;
independent reports have explicitly disjoint ownership.

| Dimension | Owner / isolation | Owned code/report | Current admission |
|---|---|---|---|
| Matrix kernels, packed decode, tensor-core feasibility | matrix agent / `dory-matrix-reference` worktree | `cuda_bd.cuh`, isolated helpers; `matrix-candidate-g0.md` | G0 → minimal G1 only if justified |
| Memory locality, allocation, tensor representation | parent / main workspace | arena evidence, shared coordination; no new production change | Arena retained for memory; throughput tuning closed absent distinct hypothesis |
| Recurrent execution, weight reuse, loop scheduling | recurrent agent / disjoint main-workspace reports only | `reference-recurrent-findings.md`, `recurrent-cache-candidate-g0.md` | Pinned actual-source G0 |
| Attention, KV and prefix reuse | recurrent agent G0, parent integration | Same report; no source edits | Reuse qualified bounded fusion/prefix/attention-only cache; no repeat of unrestricted fusion |
| Fusion, CUDA Graphs, synchronization | graph/fusion agent / `dory-graphs-reference` worktree | backend API/implementation, chain ABI tail, resident integration and isolated grouped wrapper in `cuda_bd.cuh`; `graph-fusion-candidate-g0.md` | G0 accepted: minimal default-off exact grouped decode G1; graphs deferred |
| Prefill batching, sampling, agent throughput | sampling agent / `dory-sampling-reference` worktree | new `dory_agent_path*` analysis only; `sampling-prefill-candidate-g0.md` | G0/cheap CPU measurement; no production sampler change yet |

No inference concurrency is implied by research concurrency.

Sequential experimental design is specified in `SEQUENTIAL_DOE.md`.
Source/build changes are hard-to-change blocks; runtime selectors are subplot
factors. Workload depth/context/cache are not tuning shortcuts. CPU-heavy
sampling benchmarks also wait for the timed GPU queue to avoid host interference.

## Dependency map

- Matrix decode/layout and grouped projections touch adjacent backend paths.
  Keep separate artifacts; review interfaces before combining. Never assume
  independent speedups add.
  The grouped prototype may refactor the shared body in its own worktree;
  matrix field-extraction edits remain isolated in the matrix worktree.
  Parent reviews conflicts explicitly rather than concurrent main edits.
- Graph capture requires stable buffers and explicit dynamic token/position/
  KV parameters. Do not capture invalidating allocator or host-read operations.
- Device sampling depends on exact existing RNG, penalties, top-k/p,
  logprobs, stopping/tool semantics; it must not become argmax-only inference.
- Prefix/replay/cache rollback is mandatory before speculative execution.
- Per-loop prefill can be batched; last-loop remains serial by semantics.
- Arena changes tensor storage ownership but not kernel arithmetic; reuse its
  existing gates where source/dependency identities still apply.

## Shared GPU queue

Retained lifecycle map complete32files/81diagnostics,26tests/43subtests.
No engine/server contact or newnative/GPU/timing;oldnegative receipts/
consumedclaim unchanged. M16eligibility+checkedrelease gates HOLD,
backend implementation deferred,no newinstrumentation campaign queued.
E139/E140;NO_CHANGE.

Prefix-retirement CPU specification complete21tests/43subtests. No native
probe/reclamation/GPU/timing code released. Current release-ACK interface
and actual-lifecycle eligibility gates HOLD;next evidence mapping only.
Both timing negatives/consumedclaim unchanged;NO_CHANGE. E136–E138.

New prefix-retention G0 uses CPU descriptors only (test COLI_CUDA branch,
not CUDA backend).1native probe/48stages,11tests/10subtests;0GPU/timing/
candidate/production changes. Priornoise receipts+consumedclaim unchanged.
Next retirement/eligibility contract only,no new GPUqueue entry. E134/E135.

Sole dual-counter reference diagnostic closed negative: longworker1pair4
wall11.264468%>2%,cycles co-moving.3workers cancelled,ownedprocess query
empty,logs released,claims remain consumed.0candidate/GPU/default changes,
CPUtiming deferred,no queued retry. E132/E133.

Live controller CPUqualification complete54tests/159subtests,synthetic
counters/encoder only. That pre-release checkpoint is superseded by the
negative live result above.55-file seal+
5source overlay verified,0GPU/candidate/default changes. E130/E131.

Dual-counter recorder CPUqualification complete with synthetic APIs/
encoder+actual Job handling,46tests/154subtests. Realimage neverlaunched;
55-file seal complete. No live campaign activation or tokenizer timing/
GPU work;priornoise and isolatedG1 unchanged. E128/E129.

New reference wall/cycle diagnostic proposal is sealed/disabled;offline
controller tests39/122subtests pass. No native image/counter/tokenizer/GPU
execution added. Next native dual-counter/Job CPUqualification only,
before considering any separate reference diagnostic release. E126/E127.

Isolated native selector G1 complete:1CPU suite+1ownership-selftest process,
82cases/314reference-selector IDpairs;32tests/97subtests pass. No QPC/GPU/
model release or production changes. Next independent control design only,
no automatic campaign/retry;48frozen files remain intact. E123–E125.

First-byte G0model complete:2CPU native processes(export+baseline trace/
scheduled-span bridge),22reference encodes+22span replays,27tests/86subtests.
No GPU/timing/candidate or production change;48frozen files intact.
Next isolated native correctness-only G1proposal,no control retry. E121/E122.

Untimed tokenizer allocation attribution completed,2native observers/
12encodes plus ownership-only selftests,0GPU/timing. Frozen48files intact.
24tests/83subtests pass;next non-timing matcher applicability model only,
no GPUqueue/installed/failed-reference-control changes. E119/E120.

Sole CPUreference campaign completed early-stop: longworker2 noise7.497643%
fails2%; workers3/4cancelled. No owned worker remains, logs released.
CPUtiming deferred/no retry;0GPU/candidate, installed NO_CHANGE unchanged.

CPU QPC recorder/protocol qualification complete, 44tests/111subtests;
synthetic clock/encoder only in native execution tests. Real-clock worker
unrun. Next reference-only CPU campaign is separate; GPU queue unchanged.

CPU-only tokenizer prep complete:24untimed native tokenizer starts,no model/
GPUinference.34file bindings/6vectors/native+HF/22capacity checks pass.
Future CPUreference-control plan disabled pending native clock/Jobtests;
no candidate timing or GPUqueue change. NR4route remains deferred.

No GPUwork queued from re-rank. CPUlifecycle G0passed27tests/66subtests;
cold-init staging outsidewarmrequest path,deprioritized. Select baseline-only
CPUtokenization identity/cost observation,no cache implementation or candidate
timing until independently qualified controls. NR4route remains deferred.

Reference-only campaign CLOSED_NOISE_UNRESOLVED:4starts/48quartets retained,
all4noiseblocks fail;hard checks/cleanup pass,postrunworker scanempty.
0candidate launches/no retries/no unowned stop. No warmup-only/candidate
timing queued. Separate originalG2failure remains final. See`nr4-rr-noise-live.md`.

Separate RRworker CPUqualified61tests/96subtests;real driver PE notrun.
No live launch queued/executed this increment. Identity17files/4schedules
prepared;requires explicit reference-only release with unchanged2%gate.
OldG2remains CLOSED_INVALID_NOISE;no candidate route reopened.

No new GPUrun:reference-only conditioning proposal35CPUtests/48subtests
validated;oldG2remains CLOSED_INVALID_NOISE. Separate native reference-only
path/containment must be qualified before diagnostic execution. No retryqueued.

Approved desktop G2attempt CLOSED_INVALID_NOISE after1N1worker/4RRquartets.
0candidate timed launches;all7later shapes canceled. Job exited/cleaned,
raw outputs/identities replay pass,no owned worker found,no retry queued.
57CPUtests/69subtests pass. No installed/driver/display change or unowned stop.

No timing queued:CPU-only G2proposal11tests/13subtests passes. Measurement
policy approval still required;do not interpret schedule as GPU admission.

Exact88residual campaign completed176starts/22bounded generations,40cases
reused without launch;all128corpus cases now accounted for. No retry/weights/
installed change/unowned stop/timing. Jobs/files cleaned;no owned native
process found. Do not automatically launch performance:measurement-contract
choice still unresolved under strict timing policy.

Current request's bounded remaining-boundary execution completed:6generations/
48attempts, no retry, later generations after prior pass/cleanup/identity.
44launchreports/4rejects;Jobs/files cleaned, no owned native process found.
No unowned stop/trace/device setting/installed mutation;desktop active.
No timing or remaining regular-profile sweep performed.

User's “Continues autonomously without asking” reply applied to the published
two-generation boundary scope. Completed16target exits,4expectedrejects/
12launchreports, no retries/other batches/timings/unowned stops. Jobs/files
cleaned and no owned native process found. Desktop rendering left active;
strict admission and installed runtime unchanged.

No new grant or GPU use in boundary planning. Request covers only2specified
generations/max16attempts;second contingent on first pass/cleanup/identity.
No reset/retry or implicit continuation after failure; desktop rendering and
unowned processes preserved. Waiting for scope decision.

User selected Authorize StageA. Completed only its8targets/4newpairs, no
retries, unowned process stop, trace or installed mutation. Jobs/files cleaned;
no owned native process remains. StageA grant consumed; additional corpus/
performance authority not inferred. Desktop rendering left active.

Expansion StageA is CPU-planned only; no fresh grant, GPU query or worker.
Previous8start grant consumed. Ask approval for next8targets/4new adverse
pairs with desktop allowed; no bundled full-corpus/timing authority. No
process stop, configuration change or automatic continuation.

User explicitly authorized Windows-rendering coexistence for one8start
correctness-only diagnostic. Completed8targets/4pairs with Jobs cleaned;
no other app stopped, trace, timing or installed mutation. Grant consumed;
no automatic new batch. Strict monitor/native main remain HOLD, separate
diagnostic entrypoint only. See`nr4-desktop-correctness-screen.md`.

No alternate GPU environment provisioned or contacted. Await named host/access
and owner authority for isolation qualification; current GPU-use permission
does not authorize reboot/display/driver/DDA changes, cloud spending or uploads.
Prepared NR4 screen remains unexecuted; no user application interrupted.

OS/ETW bridge research used pinned remote sources and existing local metadata
only; no additional GPU/capability query, trace or worker. Public-source branch
deferred pending new authoritative evidence; no controller reuse or monitor
timeout relaxation authorized. GPU permission stays acknowledged.

GPU-use permission now explicit; low-impact identity diagnostics executed
without interrupting gaming/apps. Fresh point snapshot showed League process/
nonzeroGPUuse, not exclusivity. No private G1/timing worker activated or
trace/driver control authorized. Do not confuse broad GPU permission with
verified exclusive interval or a qualified physical publication provider.

TDH audit used metadata APIs only; no session/controller/capturestate API was
invoked. Collector/GPU activation stays HOLD pending provider-specific
rundown and producer-cutoff contract, exact mapping and explicit owner grant.
Do not start diagnostic captures or more generic live-provider scaffolding
on the strength of714 successful schema reads.

No trace session or GPU identity query was started by feasibility audit.
Installed GPUView Log.cmd contains fixed names/unqualified stop: do not run it
or stop other sessions. Next CPU-only discriminator is TDH payload/schema/
rundown closure research. Live diagnostic collection needs a separately
reviewed explicit authorization; it is not automatically admitted G1/timing.

NR4 admission hook integration is CPU-simulation only; live native source
main/parent gate still HOLD. Eight-start generation cap now checked before
bootstrap spawn. Full256-call fixture plan needs at least32 qualified
generations; none authorized. Use prepared8-call falsification screen only
after physical provider/owner/wiring gates, not as completeG1.

NR4 reference/candidate executables now linked and offline-code-identity
checked/re-extracted. Never launched; source main and parent GPU fence still
unconditionalHOLD. Private root`Temp/opencode/dory-nr4-worker-linked-v1`.
No source/link success authorizes device G1, installed reload or GPU ownership.

New NR4 process adapter runs only CPU stand-ins; native identity is denied
before spawn. Offline pinned disassembler processes are separately contained
and read binaries only. No CUDA worker executed or installed session changed.
Next CPU option is native entry/offline linking and fresh linked-code binding;
provider/exclusive-owner admission remains HOLD.

NR4 runner has no enabled GPU path: CLI admission and native executable main
unconditionally refuse device execution pending provider/process/code-identity
integration. CPU adapter tests and offline object compilation are not GPU
ownership grants. No installed model reload/termination is authorized here.

NR4 CPU fixtures prepared/verified; exact corpus and future runner/admission
contract in`nr4-g1-fixtures-plan.md`. No runner/GPU execution implemented.
Device G1 remains HOLD pending owner-authorized exclusive idle ownership;
do not launch installed models or competing device work for fixture validation.

NR4 cache isolated compile G0 passes; exact patch/receipt archived in
`nr4-float-code-cache-compile-*`. No GPU or candidate installation.
Next candidate gate is focused actual-DLL bitwise G1 only after idle ownership
handoff; do not treat static conversion reduction as throughput evidence.

User-facing console repair applied to the installed gateway; no model reload
or GPU work performed. API was stopped and left so. The native optimized DLL
is unchanged. NR4 compile-only work remains isolated; its outputs are not
installed or GPU-admitted by this lifecycle fix.

Packed compiler CPU G0 complete (`packed-compiler-g0.md`): Q6 rolling loads
rejected before implementation; do not queue GPU work for them.
Next independent CPU discriminator is NR4 exact float-code cache compilation,
conditional on isolation and strict arithmetic/resource controls. No candidate
implemented or built here. Serving source/lease HOLD and installed ownership
are unchanged; no GPU measurement was dispatched.

Monitor/controller CPU adapter now passes85 tests/128 subtests
(`serve-boundary-monitor.md`). No live work dispatched. Current bounded
physical probe is incomplete (TimeoutError); do not reuse an old idle snapshot
as a fresh lease. Stock WDDM source never asserts complete interval coverage.
Serving reopens only for qualified provider plus explicit exclusive ownership;
independent packed-code/compiler CPU G0 remains available.

Capped private controller is CPU-tested (`serve-boundary-controller.md`):
70 tests/102 subtests, including real CPU-only worker/grandchild cleanup.
No live benchmark dispatched or installed state changed. Next serving owner
work is bounded latched-monitor adapter qualification; fresh exclusive lease
is still required. Default lifecycle preserves installed state without mutation.

Serving CPU G0 observer/matching is complete (`serve-boundary-g0.md`).
No benchmark dispatched. Read-only health is idle, but installed Dory and an
unrelated llama-server still occupy GPU resources; exclusive handoff unknown.
Do not stop unrelated work. Controller/worker preparation may proceed CPU-only;
all live measurements retain explicit resource and restoration gates.

Next residual plan: `FRONTIER_NEXT.md`. CPU-only profile extraction and its
eight tests/seven subtests are complete; source/serving reviewers ran no GPU/API
work. EXP-SERVE-BOUNDARY-001 is proposed, **not dispatched**. Packed-code liveness
and Q6 address/compiler audits are CPU G0 alternatives. Installed runtime
ownership remains unchanged; no background benchmark is left running.

**Current ownership:** the user-authorized installed experimental desktop is
active with four-loop Dory on CUDA after successful installed verification.
Do not overlap private GPU benchmarks with that user-facing runtime.
QNS actual-DLL/full-model G1 passes; initial G2 remains exploratory and QNS
G3–G5 are deferred, not deployed. Idle normal desktop CPU/GPU handoff completed
and the original loops4 CUDA runtime plus real API inference were reverified.
Further default-selector qualification remains queued. Pause/restart only with an idle/ownership
check and preservation of the user's work. CPU source research remains separate.
The QNS integrated backend and refreshed host are already strictly built;
CPU current/null/old-table ABI mocks pass (`q-norm-scale-integration-build.json`).
Reuse those identified artifacts rather than rebuilding before actual-DLL G1.

Only parent may dispatch GPU work. At most one benchmark/counter/server
acceptance process family may occupy the GPU. Child proposals are queue
requests, not authorization to execute. Source research and CPU-only analysis
may proceed concurrently.

| Queue item | State | Admission / stopping rule |
|---|---|---|
| Legacy resource-aware half-shared row-sharing build + rotating screen | Completed/rejected | Strict build and numerical gates pass; prefill −9.05% same-build, decode +0.64% inconclusive |
| Half-shared long-context G2 discrimination | Cancelled before admission | Decisive short-context prefill regression; no G3/G4/G5 expense |
| Grouped projection candidate | G1 bitwise/ABI pass; balanced G2 short−6.64%/long−5.38%, four negative pairs | Rejected. Matched-format attribution, packed combination and G3–G5 cancelled |
| Exact packed-word prefill decoder | G1–G5 pass; retained opt-in | Frozen full regression plus ten identified native-fixture supplements; no default promotion yet |
| Packed decoder hardware counters | Completed/pass | Eight selected prefill launches, strict replay; instruction ratio0.522–0.598; diagnostics not throughput |
| Serial packed-word decoder | G1–G5 pass; held-out depth2 both caches~+39%, invariant hashes | Integrated default off; actual-default promotion is separate |
| CPU radix sampler | TLS/oracles, native factorial/G4, new-prompt confirmation and frozen G5 pass; full-sort+43.11/+28.59% at short/long | Retain opt-in; no useful nucleus effect established |
| Graph/device sampling/recurrent candidates | G0 only | Queue only after source-supported feasibility and bottleneck budget |

Update states on actual completion, record artifact/source/config identities
and preserve complete pairs. Decisive performance failure closes the candidate
without expensive downstream API/regression work. No speculative GPU
benchmark is allowed to overlap an existing queue item.
Consolidated CPU-heavy G5 completed at source-frozen `1af3c5d5` in
`dory-fast-release-g5`;3070 full-suite passes plus10 verified supplemental
fixture tests/4040 combined subtests,806 remaining skips.
Grouped primitive GPU G1/refreshed host build pass; G2 completed and rejects
the implementation despite fewer launches. GPU queue is idle; its remaining
qualification/integration jobs are cancelled.
Point→norm fusion has a new disjoint source-only G0 report owner; no code or
production GPU admission. G0 now admits only isolated Q-norm→scale synthetic
prototype in `dory-point-norm-reference`, base1af3c5d5; child owns new test-only
files, parent owns future compilation/GPU admission. Standalone strict GPU G1
now passes280 bitwise cases/24 invalid cases/1,874,472 checks. Child is admitted
to minimal optional-ABI/default-off production integration in that worktree
only; full-model parity and short/long G2 remain pending. Serial/head counter
refresh is complete; GPU queue is idle. Prefill G5 ran in a frozen aa77b355 worktree,
excluding concurrent sampler changes; its ten extra fresh-worktree fixture
skips were identified and passed as targeted, byte-identical supplemental
tests using existing CPU fixtures. No full regression is claimed for the
newer serial/radix source beyond that explicit consolidated revision.

## Engineering-time budget

Critical: matrix and projection paths; mandatory: strict correctness and
identity evidence; complementary: graph/host sampling where measured;
optional: tiny active-kernel components and already-closed tuning.
Reference discovery is complete enough to rank first candidates, not evidence
that external headline speedups apply. Missing artifacts remain explicit.
