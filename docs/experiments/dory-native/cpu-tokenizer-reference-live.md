# EXP-CPU-TOKENIZE-REFERENCE-001 — reference noise stops CPU campaign

Baseline: `3c30ae46d46454ff76dd24b927c20c7e2e5ec36d`.
Requirements R1 preservation, R2 attribution, R3 bounded controls,
R4 identity/reference, R6 deferred recipients, R9 incomplete closure.
Evidence E117/E118; mechanism M15.

**INVALID_REFERENCE_NOISE. Independent campaign controls not qualified.
NO_CHANGE retained. No candidate, cache, model inference or GPU run.**

## Prediction, design and identity

The minimum discriminator was the single predeclared reference-only CPU
campaign, not a candidate comparison. Prediction: under fixed warmup and
balanced labels, the same encoder would satisfy maximum absolute RR <=2%,
median <=1%, early/late drift <=5%; otherwise stop without performance credit.

Reused the unchanged `fd8d92df…` control plan and verified `4cd04c8c…`
48-file release identity, including the original `e5775e2b…` preparation,
actual qualified serving tokenizer `c807fb1d…`, rendered 22/1047-token inputs,
frozen complete ID vectors, build receipt, actual executable `cf887d6a…`,
adapter and Job helper/interpreter identities. No rebuild or source edits.

Order short,long,long,short; four fresh workers maximum, eight warmup encodes
and eight RR quartets/worker, 64 encodes/batch. Fixed maximum 8224 encodes,
40s/worker, 180s/campaign; 0.25–2000ms batch bounds. Single invocation of
`dory_tokenizer_qpc.run(identity, out, authorized=True)`, with identity SHA
checked before release. No retry, warmup search, threshold relaxation or
outlier removal.

## Observed result

| Worker | Case | Quartets | Encodes incl. warmup | Max abs. RR | Median abs. RR | Drift | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| CPU-RR-1 | short | 8 | 2056 | 0.244472% | 0.092751% | 0.905762% | locally valid reference block |
| CPU-RR-2 | long | 2 | 520 | **7.497643%** | 3.783609% partial | undefined | stop: reference noise |
| CPU-RR-3 | long | 0 | 0 | — | — | — | cancelled before start |
| CPU-RR-4 | short | 0 | 0 | — | — | — | cancelled before start |

The second long quartet violated the 2% maximum and stopped the worker.
The first long quartet had not violated that gate. Its second quartet batch
spans were 437.8121, 437.8743, 465.7140 and 538.2436ms. The partial median
is descriptive, not completion/acceptance of the eight-quartet median gate.
The balanced early/late design was not completed for long or the campaign.

Short's median was 0.08395546875ms/encode in its single valid block.
This is an isolated component observation, not a campaign-wide estimate or
whole-request latency. Long batch spans (437.6563–538.2436ms) are raw invalid
control data: do not use them to claim a useful cache opportunity, speedup
or component-cost bound. The two-history 2ms rule cannot close this effort.

Both started workers reported QPC frequency 10000000Hz, minimum observed
positive tick 1 (0.1us), 1025 calibration reads. Raw tick monotonicity,
batch bounds, complete-ID matches, guards, schedules and accounting replay
successfully. These clock/parity successes do not compensate for noise.

2576 actual encodes: 2560 in 40 measured batches plus 16 warmups.
Measured spans total 3.8039147s (short 0.1728338s, long 3.6310809s).
Outer wrapper 5.1567583s is elapsed wall time, not measured encode cost or
total CPU time. Warmup duration, instrumentation overhead fraction and
hardware ceiling were not separately measured.

## Verification and retention

After the sole run, an offline replay:

- revalidated all 48 identity files and frozen preparation/control plan;
- parsed complete retained stdout and exactly reproduced both worker results;
- confirmed two starts, no worker 3/4 directories, and first-noise stop;
- checked empty stderr and released stdout/stderr handles for both Jobs;
- found no remaining `worker.exe` at the owned executable path.

Command result:

```
total_encodes 2576
measured_seconds 3.8039146999999995
PASS48file seal,raw stdout replay,RRdecision,2cancelledworkers,empty stderr,releasedlogs;no rerun
```

The qualified adapter requires native/bootstrap exit zero and Job active zero
before accepting logs. The owned-process query produced no rows. No unowned
process was stopped. Private root:
`Temp/opencode/dory-cpu-tokenizer-qpc-reference-live-v1`.
Retained raw receipt SHA:
`2399039c26068e5b0806284097c58d1b61df77c2bbe729331b0b77de8d5cae74`.
All seven campaign files are hash-indexed in the public result.
Reuse preceding 44tests/111subtests recorder qualification; no changed code
or repeated native benchmark was needed for this publication.

## Revised causal model, ranking and next action

The prediction of sufficiently stable controls failed for this fixed design.
The true source of the late long-batch excursion is unknown: CPU scheduling,
frequency, allocator/cache effects or encoder workload effects are hypotheses,
not measured causes. GPU NR4 noise and CPU noise are separate observations;
neither establishes the other's cause or admission status.

Defer this CPU timing route. Do not time a candidate, implement memoization,
rerun this design for assurance, increase warmup, relax gates or infer benefit
from the invalid long block. The short observation alone supports only a
narrow low-cost signal; overall usefulness and real repeat eligibility remain
unresolved. Keep NO_CHANGE highest among currently qualified alternatives.

Next work, if selected, is non-timing source/ownership attribution or an
eligibility plan that produces new decision-relevant information. Reopening
timing requires a distinct falsifiable design with independent controls and
new evidence explaining what uncertainty it resolves, not a search for
passing noise. No automatic new campaign is queued.

Transfer the negative result and stop discipline, not Dory-specific timing
effects or thresholds as recipient evidence. Recipient campaigns remain
deferred. Full-model/default gains, real-workload latency/VRAM improvements,
matched ceilings, convergence and measured transfer savings remain unproven.
