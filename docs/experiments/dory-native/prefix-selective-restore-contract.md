# EXP-PREFIX-RESTORE-CONTRACT-001 — ordering/layout contract; native HOLD

Baseline `3de011d7462781a01cbff1e76db6830263dee86d`; E144/M18.
Requirements R1 preservation, R3 minimum discriminators, R4 identity,
R6 deferred recipients, R9 incomplete closure.

**Reachable serving ring writers and ordering boundaries mapped. Copy-layout
and fail-closed contract specified and CPU-tested. Native G1 remains
unselected: actual launch-mode/CUDA ordering and numerical parity are not
qualified. NO_CHANGE retained; no native/GPU/timing/serving run.**

This advances E143's next proof, not another interval-oracle campaign.
`c/tools/dory_prefix_restore_contract.py` binds11files: contract/tests,
prior interval implementation and eight runtime/interface headers or sources.
The map is a reviewed reachable Dory serving path with drift checks, not a
whole-repository C alias-analysis theorem or historical binary attestation.

## All live-ring writers in the selected path

| Writer/boundary | Source and effect |
|---|---|
|Parallel attention current-row commit|`dory_cuda_attention.cuh::dory_scores_kernel` writes K/V at `((kh*C + position%C)*hd+j)`. Only blockY0 and one query head per KV group commit. Other query heads consume current K/V directly |
|Bounded fused attention commit|`dory_attention_fused_kernel` writes the same physical row; one query head per KV group commits. Softmax and values stages are not additional live-KV writers |
|Prefix restoration|`dory_prefix_ring_copy(...,restore=1)` sends shadow→live descriptors to `cc_copy_regions` for K and V. This writes saved rows, possibly while host position has already rolled back |
|Snapshot/save|`restore=0` is live→shadow, not another live-ring writer. Hidden snapshot is separate. Same-buffer resaves must remain ordered after all earlier shadow readers |
|State allocation/free/reset|`dory_device_init` allocates each unique slot; no initializer fills live ring contents here. Free ends ownership. `dory_state_reset` changes position/logits metadata and invalidates prefix, without zeroing or restoring device rings |

The resident forward has the only serving attention call using live K/V
handles; prefix copy is the other runtime use of those handles besides
allocation/free. Generic backend copy/zero APIs are not assumed to mutate
these private buffers through an unobserved external owner. Such an owner
would invalidate this scope and must prevent selective admission.

`dory_device_forward_rows` freezes `pos=s->position` and schedules each layer's
row r at pos+r. Per-loop layer-major batching writes the same positional
interval in distinct virtual slots. Last-loop aliases recurrent slots and
rejects multirow schedules; repeated writers at one position do not enlarge
the row set. Trace schedules remain serial. Slots with no saved ring rows
(global/full-history or capacity≤window) remain outside the selective copy.

## Submission is not retirement

| Boundary | What current source establishes |
|---|---|
|`cc_device`/`live`|Select current device context; lost context rejects operations. One admitted Dory worker owns the state. Context or stream changes by foreign work are outside admission |
|`cc_begin`|Sets in-frame metadata. It does not wait or provide mutual exclusion |
|Attention and prefix copies|Mapped calls enqueue on context **compute stream** `c->stream`, not copy stream `c->cs`. Copy-engine execution is not a separate ordering permission |
|`cc_submit(0)`|Records a compute-stream event and returns without waiting. Does not prove completion or asynchronous success |
|Successful headless forward|Advances `s->position` after submit acceptance. The interval is accepted/enqueued work, **not necessarily retired work** |
|Successful logits-producing forward|`cc_read` first calls checked `cc_finish`, joining compute and active copy streams, then performs host read; finite-logit validation precedes position advancement |
|Save/restore publication|Save publishes checkpoint metadata after submit acceptance; dirty restore publishes position n and clean metadata after enqueue/submit acceptance. Device work can still be pending |
|`cc_finish`/failure|Checked synchronization can expose deferred errors; `cc_ok` latches lost context. Resident forward failure sets device failed; wrappers invalidate checkpoint. Completion cannot be inferred from earlier host counters |

**E143 clarification:** its word “committed” denotes successfully published
enqueue extent in headless paths, not GPU retirement. Correct selective
restoration does not require inventing a new per-restore synchronization:
it requires all accepted writes, snapshots, restores and later consumers to
be correctly ordered and live until their queue use completes.

For example, the required dependency is:

```
snapshot -> writes [n,P) -> restore hidden + selected rows -> next forward
```

The host may publish P, then n, then P' before any of these retire. Consecutive
restores and forwards must retain the queued ordering. A clean repeated prepare
does not cancel the prior queued restore.

`backend_gpu_compat.h::coli_launch` can select programmatic dependent launch
(PDL) by device/PTX/environment; copy kernels contain `COLI_PDL_WAIT`.
A `c->stream` argument alone is not a qualification receipt for every effective
launch variant. Actual-image launch/dependency behavior, including attention
consumers, must be pinned and proven before native selection. This review
reports **no observed CUDA ordering failure** and makes no defect claim about
the installed binary. It does not change PDL flags or the installed runtime.

## Copy-layout contract (disabled specification)

Capture an immutable key/owner, n, P, geometry and snapshot buffers before
enqueueing anything. Require the original full-restore eligibility plus
exclusive ownership and coverage of every accepted write. For each saved slot:

- C=live capacity; R=saved rows=min(n,C); H=KV heads; D=head dimension.
- Intersect accepted positions [n,P) modulo C with physical saved rows [0,R).
  At least one full turn restores [0,R); otherwise zero/one/two sorted
  disjoint half-open spans [a,b).
- For **each span and each KV head h**, in float elements:

```
dst = (h*C+a)*D
src = (h*R+a)*D
len = (b-a)*D
```

- Preflight every slot/span/head, K and V, before the hidden copy or any ring
  mutation: valid nonaliasing buffers, geometry, nonnegative spans, checked
  integer products, and `offset <= buffer_bytes/4`,
  `len <= buffer_bytes/4-offset`. Do not rely on wrapping addition/multiplication.
- Emit one H-region call per K/V/span, or a separately proven equivalent.
  Existing `p->regions` has room for H entries, **not automatically 2H**.
  Reuse it per span; do not overflow it to concatenate two spans.
- Zero spans emit no ring copy; they **do not** remove hidden-device restore
  or existing host hidden/logits restoration. Full-history storage stays in place.
- All source/destination pitches remain the saved/live pitches; do not
  substitute span length for either pitch.

`cc_copy_regions` preflights ranges, then consumes descriptors into `CcRegK`
by value, grid launch parameters by value, or immediate memcpy arguments.
It does not retain the host `CcRegion*` in queued device work. Descriptor array
reuse after the call is therefore source-consistent; device buffers themselves
must still remain live. Kernel/grid/memcpy dispatches may differ by sizes and
`COLI_CUDA_COPY_K`; each effective route needs native coverage.

No reservation, checkpoint bytes, save count, resize/free path, arithmetic,
depth, context, RNG, sampler or public capability may change. Existing resize
synchronization is not elided. The independent M16 unchecked-free gap is not
fixed or used to justify new release behavior here.

## Cancellation, resave and failure contract

1. **Cancellation:** `dory_control` is polled between native token/chunk calls,
   not inside a batch. Accepted rows before cancellation count even if still
   queued. Before-DATA cancellation after headless chunks must preserve that
   extent. Cancellation alone neither invalidates a valid checkpoint nor
   authorizes discarding pending operations. EOF exits serving; no reuse of an
   unowned process's abandoned state is admitted.
2. **Repeated restore:** publish clean/n only after all hidden/ring operations
   and submit have been accepted. A subsequent write must enqueue after the
   restore even though the host has already reset position.
3. **Extension resave:** all extension writes and any earlier restore complete
   in queue order before the next live→shadow save overwrites shadow bytes.
   Host R/pitch changes must not mutate parameters already passed by value.
   Grow/resize must preserve existing checked finish before changing buffer
   lifetimes. This source map is not a native resave/resize proof.
4. **Preflight rejection:** no partial selective enqueue. If original baseline
   eligibility remains valid but selective interval coverage is unknown, only
   the unchanged full-restore path may be considered. Invalid/foreign/failed
   state follows baseline miss/error behavior, not an optimistic copy skip.
5. **Partial enqueue or submit failure:** previously accepted operations may
   still execute. Invalidate checkpoint and latch device failure as current
   failed-restore handling does; prohibit subsequent restore/save/forward using
   that failed state. No rollback, retry or success publication.
6. **Deferred device/read failure:** latch failure/invalidate when observed;
   earlier metadata publication is not completion evidence. Do not clear the
   latch to recover a shorter interval.
7. **Cleanup:** no new allocation/free in the selective restore proposal.
   Do not reuse/free live or shadow storage while queued users can reference
   it. Lost-device cleanup remains a native/backend obligation, not a model
   success or hypothetical release acknowledgement.

## CPU discriminator and verification

`QueueModel` explicitly defers snapshot reads, current-row writes, hidden
restore and K/V-region copies. It assumes owned immutable geometry and a FIFO
queue; it is not a CUDA emulator. Twenty-four paired full/subset scenarios
perform96rounds across near-wrap/full-ring checkpoints, batching versus
last-loop alias writers, headless/headful forwards, pending saves, pending
restores and repeated clean prepares. Final complete K/V/hidden/logits/position
bytes and shadow contents agree.

Adverse tests cover cancellation at1/3/8-row boundaries, unknown/foreign
identity, partial accepted forward writes before failure, all6restore failure
positions (hidden + K/V for two spans, plus submit), late completion failure,
zero spans retaining hidden restoration, packed/live head pitches, descriptor
copy-by-value, forbidden last-loop batching and intentionally reordered work.
**Reordering restore before a writer produces a whole-state counterexample**;
FIFO is a required assumption, not something silently established by byte parity.

From `c/`:

```
python -m pytest tests/test_dory_prefix_restore_contract.py -q
11 passed, 5 subtests passed in 0.15s

python -m pytest tests/test_dory_prefix_restore_contract.py tests/test_dory_prefix_restore_g0.py tests/test_dory_output_buffer_g0.py tests/test_dory_attention_scratch_g0.py tests/test_dory_prefix_lifecycle_evidence.py tests/test_dory_prefix_retirement_contract.py tests/test_dory_prefix_retention_g0.py tests/test_dory_lifecycle_g0.py -q
53 passed, 83 subtests passed in 1.03s
```

Private receipt: `Temp/opencode/dory-prefix-restore-contract-v1/contract.private.json`,
SHA `63cda6a3a86b7d445d9e8f616d69817f28bae48f3fe30d5cb840ec4e9825355d`.
Eleven input hashes rechecked unchanged. No failed tests in this increment.
No native compiler/worker, CUDA call, server contact or timing campaign.

## Decision

The source map and disabled contract are established; **do not select native
G1 from CPU FIFO assumptions alone**. Before selection, resolve the exact
launch/dependency variant and define a bounded native correctness-only plan
for full K/V, hidden and complete logits under all mapped boundaries,
including resave/resize and faults. Do not expand this into candidate timing:
independent valid controls remain mandatory, and failed designs stay closed.

Transfer the layout/order/failure exclusions through M18, not CUDA correctness,
latency savings, traffic frequency or copy-byte totals. Recipient campaigns
remain deferred. NO_CHANGE remains incumbent; G2–G5, new real-workload gains,
matched ceilings, convergence and measured transfer savings remain incomplete.
