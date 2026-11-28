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

Only parent may dispatch GPU work. At most one benchmark/counter/server
acceptance process family may occupy the GPU. Child proposals are queue
requests, not authorization to execute. Source research and CPU-only analysis
may proceed concurrently.

| Queue item | State | Admission / stopping rule |
|---|---|---|
| Legacy resource-aware half-shared row-sharing build + rotating screen | Completed/rejected | Strict build and numerical gates pass; prefill −9.05% same-build, decode +0.64% inconclusive |
| Half-shared long-context G2 discrimination | Cancelled before admission | Decisive short-context prefill regression; no G3/G4/G5 expense |
| Grouped projection candidate | G0 accepted; G1 isolated prototype in progress | Bounded by-value descriptors, original logical grids, unchanged dot tree; parent GPU gate pending |
| Exact packed-word prefill decoder | G1–G4 passed; integrated default off | G5 configured regression pending; no default promotion |
| Packed decoder hardware counters | Completed/pass | Eight selected prefill launches, strict replay; instruction ratio0.522–0.598; diagnostics not throughput |
| Serial packed-word decoder | Strict isolated build running | Separate selector, same validated helper; GPU G1/screen not admitted yet |
| CPU radix sampler | Corrected CPU G2 promising; hardening in progress | Parent initially selected old probe; invalid trial preserved. Correct candidate~89% lower top_p1 sampler latency, no real-agent claim |
| Graph/device sampling/recurrent candidates | G0 only | Queue only after source-supported feasibility and bottleneck budget |

Update states on actual completion, record artifact/source/config identities
and preserve complete pairs. Decisive performance failure closes the candidate
without expensive downstream API/regression work. No speculative GPU
benchmark is allowed to overlap an existing queue item.
GPU queue is idle after the completed packed-word counter capture.
Grouped and serial backend builds run independently, without GPU initialization
or timing. Their future GPU G1/screen jobs remain queued. CPU-heavy final
regression requires a frozen main source snapshot after pending sampler
integration, not mixed revisions.

## Engineering-time budget

Critical: matrix and projection paths; mandatory: strict correctness and
identity evidence; complementary: graph/host sampling where measured;
optional: tiny active-kernel components and already-closed tuning.
Reference discovery is complete enough to rank first candidates, not evidence
that external headline speedups apply. Missing artifacts remain explicit.
