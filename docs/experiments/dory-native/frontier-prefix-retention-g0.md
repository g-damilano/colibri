# EXP-PREFIX-RETENTION-G0-001 — feasibility-first frontier re-rank

Baseline: `98c2efed67eb7e7efc20c336c3ac0240cc2f6cd1`.
Requirements R1 preservation, R2 resource attribution, R3 cheap new
discriminator, R4 scope/reference, R6 deferred recipients, R9 incomplete.
Evidence E134/E135; M16.

**New non-timing G0 passes. Actual prefix control flow with CPU descriptor
backend only; no CUDA, inference, timing, reclamation candidate or promotion.
NO_CHANGE remains installed. Both failed CPU diagnostics remain untouched.**

## Re-rank against NO_CHANGE

These are information priorities, not estimated speedup/probability scores.
No Amdahl fraction, physical-memory reduction or matched ceiling is available.

| Disposition | Mechanism/metric | Evidence and uncertainty | Minimum discriminator |
|---|---|---|---|
| Deployment incumbent | NO_CHANGE | Only qualified engine path; no new correctness/latency risk | Retain |
| **1 selected, now executed G0** | H-PREFIX-HIGHWATER: checkpoint reservation over a warm request lifecycle | Existing docs distinguish copied/reserved bytes and576/216MiB full-ring payload. New question: does short re-save or miss/reset release the grown reservation? This is different from dead KV slots or prefix hit frequency | Actual prefix code + descriptor-only CPU allocator,8geometry profiles/48stages below |
| Conditional next information | Retirement/eligibility contract for possible prefix reservation management | Repeated allocations/frees may hurt latency; invalid intervals may be brief; valid cache must not be evicted | Prove async ownership/error contract and useful lifecycle eligibility before any G1 |
| Deferred | First-byte selector performance, CPU tokenization/workspace/cache timing | Isolated selector G1 retained; original RR and distinct wall/cycle diagnostic failed. Co-moving cycles are not a cause diagnosis | No retry, warmup/threshold search or candidate timing |
| Startup backlog | Immutable scale staging |217uploads before READY; zero direct warm-path fence removal | Reuse completed G0, no rebuild |
| Deferred/research | NR4/QNS/strict-serving boundary, attention/graphs, multi-owner sharing | Existing noise/authority/resource/arithmetic/concurrency gates unresolved; singleton sharing not assumed | Require genuinely new applicability evidence, not generic searches/recipient runs |
| Closed absent distinct mechanism | Dead boundary KV planes, grouped/Q6rolling/occupancy neighbors | Existing live-slot compaction/compiler reuse/negative evidence | No assurance reruns |

The prefix memory uncertainty is cheap to discriminate without measuring time,
loading weights or claiming a GPU lease. It does not turn prior noisy CPU
spans or operation-count ratios into performance evidence.

## Exact new question, hypothesis and scope

H-PREFIX-HIGHWATER predicts that geometric ring allocation survives:
short save -> long save -> short re-save -> reset/invalidate -> prepare miss,
and is released only by explicit prefix free.
Counterprediction: invalidation/miss reduces requested payload to zero or
the short checkpoint's copied size. No candidate policy is implemented.

Reuse existing `PREFIX.md` semantics/counts, rather than rerun its qualified
GPU prefix parity tests. That document already states576MiB per_loop/
216MiB last_loop at a full1024-row ring. **Those ceilings are not a new
discovery.** New evidence is their lifecycle persistence after short save and
invalidation, across the context/window boundary, with copy versus reservation
observed separately.

`c/tests/dory_prefix_retention_g0.c` compiles unchanged `c/dory_prefix.h`.
`dory_physical`, `dory_cache_slot`, `dory_state_reset` are extracted verbatim
from unchanged `dory.h` into a retained generated header. Shape/state shells
and `CcBuf` are explicitly mocked, not the production state ABI.
`COLI_CUDA` selects prefix branches in this standalone test, **not** a CUDA
build/link or GPU execution.

The fake backend allocates only small CPU descriptors. Its byte counts model
requested payload; copies check logical bounds, not actual content. Completion
always succeeds. It provides no stream retirement, failed-CUDA cleanup,
asynchronous byte parity, physical VRAM or timing evidence.

Metadata comes from the retained qualified snapshot config (read-only):
d2560,nk4,hd256,ni16/nr40/no16,loops4,72physical/192virtual layers,
window1024 and exact nine-group pattern. Bound sources include the real
resident-cap formula and `CcRegion` layout.
Read the frozen22/1047-ID vectors without tokenizing again.
Synthetic hidden/logit arrays and positions satisfy save preconditions;
no forward pass or logits correctness is claimed.

Eight profiles: per_loop/last_loop x capacity256/1024/2048/8192.
Six stages each. The long save uses `min(1047,capacity-1)` IDs; small-capacity
blocks are thus explicitly truncated fixtures, not legal1047-token requests.
One CPU probe, max10s, max60s compiler leaf, existing strict flags/nonce Jobs.

## Result: logical requested device payload only

| Mode/capacity | Unique snapshotted rings | Last short ring-copy bytes | Reserved after short re-save AND miss/reset |
|---|---:|---:|---:|
| per_loop,256 or1024 |0|0|10240|
| last_loop,256 or1024 |0|0|10240|
| per_loop,2048 or8192 |72|12976128|**603990016**|
| last_loop,2048 or8192 |27|4866048|**226502656**|

Reservations include10240hidden-state bytes; ring-copy counters do not.
At capacity<=window, full-context addressing needs no overwritten-ring
snapshot. At capacity>window, the long fixture saturates1024rows per ring;
the next short checkpoint copies22rows but retains the high-water buffers.
Reset/miss makes `valid=0` without reducing those reservations.
`snapshot_bytes` remains a last-copy counter after invalidation, not live/
valid data or memory released. Explicit `dory_prefix_free` returns the modeled
prefix payload to zero in every profile; base state KV/weights are excluded.

For the modeled long-then-short case, full-ring reservation exceeds current
short ring-copy payload by591003648bytes per_loop or221626368last_loop.
These are conditional logical slack counts, **not demonstrated savings**.
The installed capacity/actual request sequence, invalid-residence duration,
prefix hit rate and real allocator/device memory behavior are not measured.
Prefix-disabled traffic owns no such checkpoint.

## Ownership challenge and exclusions

Source `dory_prefix_save` grows `allocated[slot]` only when required, preserves
capacity on shorter saves, snapshots once per aliased slot, and invalidates
before committing. `dory_state_reset` calls invalidation, not prefix free.
This confirms a deliberate capacity/reallocation tradeoff, not an incorrect
model output or unqualified bug fix.

Manual source review of `cuda_chain.cu::cc_buf/cc_free` finds ordinary device
cudaMalloc and stream synchronization/free on buffer teardown, not a demonstrated
free-list optimization. `cc_free` may synchronize both compute and copy streams,
has void/error-limited reporting, and conditional device/lost-state behavior.
The CPU mock does not exercise these branches. Reclamation is therefore not
free, immediate, failure-safe or latency-neutral by inference.

Any later policy must retain all valid checkpoint data/cache capabilities,
prove retirement of pending snapshot/restore users, preserve aliasing,
handle allocation/device failures and measure reallocation/latency interactions.
Discarding a valid checkpoint to advertise lower memory violates this task.
Releasing already-invalid storage or right-sizing a valid checkpoint have
different obligations; neither is selected for G1 here.

## Verification, failures and retention

From `c/`:

```
python -m pytest tests/test_dory_prefix_retention_g0.py tests/test_dory_lifecycle_g0.py -q
11 passed, 10 subtests passed in 0.31s
```

Checks include default denial before reads, exact mapping/reset extraction,
source contracts, native48stage replay, size/copy/slot/valid/free rejections
and inherited startup lifecycle G0. No GPU/numerical/performance qualification.

Preserve preparation failure: the first guard's expected pattern literal
accidentally had ten eight-character groups rather than nine. It rejected
before output-directory creation/build/native execution. Corrected only the
test shell/guard to the actual72-layer metadata. No model/config/production
edit or timing retry. Failure receipt:
`Temp/opencode/dory-prefix-retention-preflight-failure-v1.json`,
SHA `9f263be677078ddd7c48909d5691417ee5984b3ab646dc498ea58954048b510b`.
Initial unit check skipped the not-yet-created native receipt; final command
has no skips. The corrected native probe passed once.

Success root: `Temp/opencode/dory-prefix-retention-g0-v1`.
Raw receipt SHA `17b01938fe39a02fd9ae4f13a271e8164bdc0fbcc45a9d20a9aaf40b64f3af86`.
Image SHA `1ee0d8009bcb35df1242712e70bfb501506135593bdbd200dc08b0bf57f3afc5`.
All source, config, IDs, generated mapping and log identities replay.
Both CPU negative receipts and the consumed diagnostic claim remain unchanged.

## Decision and next minimum discriminator

G0 confirms conditional retention in the source-control-flow model, not safe
reclamation or real workload headroom. Advance only a bounded **non-timing
ownership/retirement and eligibility contract** for this new resource question.
Before G1, challenge with NO_CHANGE, brief invalid intervals, full-valid-prefix
preservation, repeated grow/shrink, outstanding copies and failed retirement.
No production patch, timer campaign or GPU reservation is queued.

Recipient caches must independently map snapshot ownership, windows, aliasing,
allocation/retirement semantics and workload eligibility. Transfer the method/
negative cases, not Dory byte totals or measured gains. Recipient campaigns
deferred. Full-model/default gains, actual latency/VRAM improvement, matched
ceilings, convergence and transfer savings remain unestablished.
