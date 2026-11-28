# QNS integration: independent read-only admission review

Experiment: `EXP-QNS-001`. Baseline: `B-DORY-1AF`.
Reviewed candidate: isolated `dory-point-norm-reference`; DLL `de139b72…`,
fresh profiler `f350ecd0…`, identified by the existing build manifest.

A separate-context source reader found no blocking arithmetic, indexing,
ordering, ABI or resident-routing defect. This is **review**, not a GPU pass,
independent implementation, second-device replication or clean assurance round.

## Admission controls

- Actual-chain G1 must require the new tail:280 complete-buffer cases,
  24 invalid cases, zero failures. Old-DLL NOT_TAKEN fallback is not activation.
- Full-model G1 must compare off/on complete exported vectors, not only
  top-1 or within-arm serial/prefill agreement.
- Existing prefill harness covers depths1–4, both caches, reset, prefix and
  headless/continuation, but its capacity18 cannot prove sliding-ring wrap.
- Model metadata gives window1024. Use capacity1100 and prime1024: the
  warmup plus primer cross the real sliding window. Full-context capacity
  itself must not wrap or be silently reduced.
- Check loops1/4, both caches, short and wrapped histories; prime31 also
  exercises accepted batch8 plus a partial tail. Last-loop remains serial.
- Require the expected **2A chain-op reduction**, unchanged matvec/transfer
  accounting and resident execution. This means **A fewer launches**, not2A.
- Reject startup selectors`2` and`bogus` in resident mode.
- Unexpected bit differences require investigation before timing, even if
  numerical tolerances might accept them.

The retained FP32 square, FP64 reduction, FP32 inverse and separately rounded
normalization/scale products are unchanged. Moving Q scale before independent
K normalization is safe for the distinct resident Q/K buffers.
Only NOT_TAKEN may use the reference path; INVALID/ERROR terminate execution.

## Initial timing decision

After G1, parent selects the smaller initial screen: full depth/per_loop,
histories32/1025,32 synchronous-logit tokens, two adjacent balanced pairs
`off,on` then`on,off`. This is a one-factor blocked design, not a factorial
grid. Other-cache timing and held-out confirmation are conditional on an
effect worth retaining. G1 already covers both caches.

The reviewer suggested more paired replication if resolving a0–3% effect is
decision-relevant. Neither a tiny positive median nor two pairs establish a
reliable benefit. **NO_CHANGE remains admissible**. Enqueue-only latency
samples from headless/final-only operation are not synchronous decode latency.

## Limits

Runtime tests do not establish wrong-physical-device handling on a second GPU,
all cross-object raw aliases, or injected failure inside the QNS launch.
Existing already-lost-context injection is not direct QNS launch injection.
These limits must remain visible rather than inflated into comprehensive
fault qualification.

The parent owns the serialized GPU queue and normal desktop handoff/restoration.
Recipient campaigns and installed QNS deployment remain unauthorized.
