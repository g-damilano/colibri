# EXP-CPU-TOKENIZE-DUAL-LIVE-001 — co-moving excursion; diagnostic stopped

Baseline: `4db8ac2e89b95dfb1df182387f42c94321502f47`.
Requirements R1 preservation, R2 attribution, R3 bounded diagnostic,
R4 independent evidence, R6 deferred recipients, R9 incomplete closure.
Evidence E132/E133; M15.

**INVALID_REFERENCE_NOISE / CO_MOVING_EXCURSION. Sole release consumed.
Workers2–4 cancelled; no retry, candidate timing, model/GPU run or gain.**

## Prediction, release and identity

The new diagnostic asked whether a wall excursion dissociates from raw
owned-thread cycle movement. It was not a repeat of the old RR design, a
candidate comparison or a replacement for G2 controls. E126–E131 predeclared
its counter semantics, budgets, gates, native recorder and controller.

Released once through:

`dory_tokenizer_live_controller.run(seal, out, authorized=True)`

Pinned55-file identity `313dbbae…`, five qualified controller/test sources,
plan `113e94c2…`, native image `df8ea0df…`, actual serving tokenizer
`c807fb1d…` and original complete1047/22-token input vectors all reverified.
No source/build/threshold changes. The canonical campaign claim and first
worker's native-start claim were atomically consumed.

Fixed worker order long,short,short,long;8warmups/worker,8batches of64encodes,
4disjoint reference pairs. Maximum2080encodes/4workers/75s campaign,
15s parent worker/14s native and56s measured spans. Thresholds2%maximum,
1%median,5%drift unchanged. First failure cancels later workers.

## Observed result

Only **CYCLE-1,long** started. It encoded8warmups+512measured reference calls
(520total), all8batches, then failed the fourth pair maximum:

| Pair | Order | Wall reduction | Raw-cycle reduction |
|---|---|---:|---:|
|1|AB|1.700623%|1.687982%|
|2|BA|1.367264%|1.411614%|
|3|BA|-0.263511%|-0.245553%|
|4|AB|**-11.264468%**|**-11.062746%**|

Both negative reductions mean B's observed value increased relative to A,
not that a candidate slowed down. Both labels are the same reference.
The fourth pair's absolute wall reduction exceeds2%; the same-sign raw-cycle
movement also exceeds2%, producing **CO_MOVING_EXCURSION**.
The first three pairs had passed the maximum gate. Median/drift completion
cannot compensate for this failure; no later worker was admitted.

Raw QPC batch spans in ms:

`425.5734,418.3360,419.4148,425.2288,423.3715,422.2588,430.1668,478.6228`

Raw cycle differences (not seconds,frequency or utilization):

`1909864211,1877626049,1881923145,1908869013,1900097348,1895443039,1929292858,2142725624`

Measured QPC spans total **3.4429729s**. No outer-wrapper or total CPU-time
measurement was retained; do not invent one from file timestamps or cycles.
These invalid reference spans are not accepted component-latency/usefulness
estimates or a cache/selector gain forecast.

Header QPC frequency10000000Hz, minimum observed positive tick1(0.1us).
Counter/clock monotonicity, query brackets, timer bounds, owned-thread checks,
complete-ID comparisons, count/guard checks, footer accounting and cleanup
all passed on the recorded path. They do not offset failed noise.
Cycles include API-defined user/kernel activity and query fringes; CPU counter
implementation/frequency effects still limit interpretation. No cycle-to-time
conversion was performed.

CYCLE-2(short),CYCLE-3(short),CYCLE-4(long) were cancelled before their
directories/starts. No candidate or held-out timing followed.

## Verification and retained evidence

After the sole release, offline replay:

- Reverified55native files and5controller/test source bindings.
- Parsed complete retained stdout, reproduced native footer, all pair
  reductions, failure decision and co-moving signature.
- Confirmed1worker attempt/1complete native execution,520recorded encodes,
  zero candidate encodes, no pending release and3cancelled workers.
- Checked campaign/native-start claims, absence of later-worker directories,
  empty stderr and released stdout/stderr handles.
- Queried only the owned image path; no remaining worker process was found.

Command result:

```
PASS pinned55files+5sourceoverlay,rawstdout/counter-signature/footer replay,claims consumed,3cancelledworkers,releasedlogs;0retry/candidate/GPU
```

The qualified controller additionally required native/bootstrap exit zero,
zero active Job descendants and deadlines before returning. All logs/claims
remain retained. No unowned process was terminated.
Reuse the preceding54tests/159subtests source-matched CPU qualification;
no repeated benchmark or new code/test run was needed for this publication.

Private root: `Temp/opencode/dory-tokenizer-dual-diagnostic-live-v1`.
Raw receipt:
`2b76108b699b15b8c0a38f0fef0677d29dd8960d9bfb2ac98d163b50782c8ebc`.
Campaign claim:
`5ea2ae508539e3decded3b7bc3bf08e60fd0e6d3d697af7c95298fa4f3852ea4`.
Five campaign files plus the external canonical claim are hash-indexed in
the public result. The claim is not cleared after a failed or incomplete run.

## Revised causal model and queue

The observed fourth pair does **not** support wall/cycle dissociation on that
pair; it instead co-moves in both channels. This does not falsify all possible
dissociation, identify the old7.498% event's cause, prove scheduling was absent,
or establish allocator/cache/frequency/work as the cause. It gives new
decision-relevant channel evidence but no accepted performance result.

Close this diagnostic negative and retain the consumed claim. Defer the CPU
timing route. Do not rerun it for assurance, increase warmup, relax thresholds,
switch to cycles as the latency metric, or time the G1 selector.
The old RR negative remains separate evidence and unmodified.

NO_CHANGE remains the only qualified deployment choice. The isolated selector
retains focused G1 correctness, not G2–G5. Next re-rank non-timing/frontier
information against its engineering cost; any future measurement reopening
needs distinct decision-specific evidence and independent matched controls,
not another search for passing noise. No automatic campaign is queued.

Full-model/default gains, real-workload latency/VRAM improvements, matched
ceilings, convergence and measured transfer savings remain unestablished.
Transfer the negative result/unit/stop discipline, not a scheduling diagnosis,
Dory counter ratios or measured recipient gain. Recipient campaigns and
upstream PR remain deferred; production,strict reference/admission unchanged.
