# EXP-QNS-001: actual-chain/full-model G1 and initial G2 decision

## Outcome

**G1 passes; retain NO_CHANGE in production.** QNS remains isolated/default
off, not installed or promoted. G3–G5 are not admitted on this screen.
The original installed four-loop CUDA runtime was restored and completed a
real API inference afterward.

Evidence: `q-norm-scale-integrated-g1-g2.json`,
`qns-monitor-stop-control.json`, `qns-installed-restoration-smoke.json`;
independent review: `q-norm-scale-independent-review.md`.

## Identity and correctness

The runner checked every binary/source hash in the existing integration build
manifest and the unchanged original GGUF SHA before handoff. No rebuild.
DLL `de139b72…`, profiler `f350ecd0…`, actual-chain host `e612d6c2…`.

- Actual DLL:280 complete-buffer cases,24 invalid cases,
  **1,878,978 checks, zero failures**. Expected lost-chain diagnostic retained
  privately. This is distinct from the earlier standalone1,874,472 checks.
- Prefill: depths1–4 × both caches × off/on; all16 independent NVIDIA
  numerical comparisons pass, and all8 off/on full exported vectors are
  bitwise equal. Within-arm continuation/reset controls also pass.
- Profiler: depths1/4 × both caches × histories32/1025; eight off/on
  pairs each export nine full-vocabulary vectors, all byte-identical.
  Capacity1100 exceeds the metadata window1024, so long history exercises
  sliding-ring wrap, not just a large unwrapped state.
- All pairs execute resident; unchanged matvec/logical-byte/activation-transfer/
  output-projection counts. At loops4, eight ROI tokens remove1536 chain
  ops, corresponding to768 launches, not1536 launches.
- Resident selectors`2` and`bogus` reject with the intended diagnostic.

No tolerance relaxation, altered weights/depth/cache semantics or unsupported
last-loop batching. Packed prefill/serial and arena fixed on, strict arithmetic
fixed, diagnostics off. Full-model file-output runs are **not** timing evidence.

## Minimal balanced screen

One factor QNS0/1, loops4/per_loop,32 synchronous-logit ROI tokens.
Each history has adjacent pairs `off,on` then`on,off`, fresh processes.

| History | Reference tok/s | Candidate tok/s | Median-rate contrast | Paired contrasts |
|---|---:|---:|---:|---|
| 32 | 42.78697 | 42.94368 | +0.37% | +1.66%, −0.93% |
| 1025 | 34.10504 | 34.72858 | +1.83% | +2.33%, +1.33% |

These observations lie within the preregistered0–3% planning range, but
neither two pairs nor the short-history sign reversal establishes useful gain.
The aggregate process duration in the receipt includes load/primer and
correctness work; it is not an estimate of GPU-active minutes.

### Monitor failure is not a kernel failure

The original receipt intentionally remains unchanged:
`passed=true` is procedural, `G1_passed=true`, but
`timing_environment_valid=false`. Do not use its procedural flag as
performance acceptance.

One unrelated LM Studio server was GPU-resident and left untouched. Its64
per-process GPU samples were known and all zero; stderr was empty.
Independent CPU-light controls reproduce PowerShell returning0 for bounded
`Get-Counter`, but1 after an intentional pipeline `break`, despite valid
counter status0 and empty stderr. The initial validator required exit0 and
therefore flagged the monitor's planned stop.

This explains that false alarm, but does **not** retroactively certify complete
timing coverage: first sample arrived about1.36s after the first screen process
started, and1s sampling cannot exclude every short competing burst. Keep these
rates exploratory, without confidence intervals or a verified speedup claim.
Do not rerun GPU work solely to make a small positive number publishable.

## Revised causal model and queue

Removing96 launches/token at full depth can yield a small effect, but launch
count is not proportional to elapsed time. Matrix work still dominates, and
the removed operations overlap stream submission/device work. No evidence
supports enlarging this fusion into serialized gated FFN/attention CTAs.

1. Freeze this correct candidate and retain NO_CHANGE in the installed engine.
2. Defer G3–G5 and other-cache timing. Reopen only when a genuinely exclusive
   idle handoff is available **and** resolving a roughly1–2% effect is worth
   the qualification/maintenance cost.
3. If reopened, start monitoring before warmup, verify status/coverage explicitly
   and terminate through a bounded pipeline; use balanced longer ROI pairs,
   then held-out confirmation only if the decision changes.
4. Prefer CPU source/dispatch analysis of dominant packed-matrix residuals and
   matched real-serving latency decomposition over more QNS parameter search.
   Graph attention islands remain conditional, not automatically admitted.

## Preservation and transfer

Normal desktop model control moved the idle same profile to CPU and back,
with scheduler counters checked between private runs. Installed DLL
`1233173a…`, original API configuration and child environment were reverified.
Post-restore real inference returned2 tokens, stop, healthy idle scheduler.
No LM Studio process, authentication, weights or installed artifact was changed.

M05 now has integrated correctness evidence, not a recipient speed prior.
Dory's particular normalization equation/reduction and scale placement must be
established independently in each recipient. Recipient prediction error and
measured search savings remain null; no recipient campaign occurred.
