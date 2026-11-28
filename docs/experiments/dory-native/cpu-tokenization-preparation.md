# EXP-CPU-TOKENIZE-BASELINE-001 — untimed preparation

Baseline:`d0f2d524aa9434883c0c93ad9191826c74b596cc`.
Requirements:R1preservation,R2component attribution,R3bounded discrimination,
R4identity/reference,R6deferred recipients,R9incomplete closure.
Evidence E113/E114. **Preparation passes;no tokenization timings,candidate
implementation,cache change,GPU run or inference.**

## Actual tokenizer,rendering and build

The qualified serving tokenizer SHA is
`c807fb1d03eaf95ff61f8bdfe9bb62372394fdc0e24448addf2345af29bae141`,
matching `tokenizer-acceptance.json` and `sampling-native-factorial.json`.
The retained earlier model-link file instead hashes`748dddee…`;it was not
substituted or modified. This distinguishes actual asset identity from a
directory label. Both retain131072vocabulary entries/1000added tokens and
null normalizer,but that alone does not establish equivalence.

Used the retained serving snapshot,read-only,with current config SHA
`398cd79a…`. This binds the snapshot metadata;it does not attest a currently
loaded installed engine or equate its full config with historical variants.
No GGUF/model weights were loaded. The tokenizer vocabulary was loaded.

Rendered five synthetic messages through the actual
`c/openai_server.py::render_chat_dory`,with thinking off,reasoning`none`,
tool choice`none`,generation prompt on. The sixth raw-empty input is an encoder
edge case,**not**an empty API request. Exact UTF8bytes/hashes and native IDs
are retained;the generator is `dory_tokenizer_baseline.cases`.
These cases use LF;CRLF/invalid-UTF8 behavior is not qualified by this set.

Reused `c/tests/dory_tokenize_harness.c` unmodified. Added only the standalone
untimed `c/tests/dory_tokenizer_capacity.c` to check bounded capacities and
head/tail sentinels. Neither imports a model/backend or has a timer.
Both compile against actual`c/tok.h`/JSON/Unicode tables.

GCC16.2.0(driver SHA`7e7ed95e…`) flags:

`-O3 -std=gnu11 -D_FILE_OFFSET_BITS=64 -march=x86-64-v3 -ffp-contract=off -fno-fast-math`

Removed inherited compiler include/search/flag overrides. Bound compiler,
sources,preprocessor output,build stdout and executable hashes.
Preprocessed both the native Dory source route(`COLI_CUDA`defined,**not linked
or executed**) and CPU harness:both have TOK_NFCabsent and_FILE_OFFSET_BITS64.
The CPU harness has COLI_CUDAabsent. This establishes source/macro scope,not
binary equivalence to the installed inference executable.
Both CPU build exits0/empty stderr.

## Complete untimed token-ID checks

Two fresh native processes encode all six inputs in forward/reversed order.
Compare every ID,not just counts or hashes. An independent Hugging Face
`tokenizers`0.23.3 Rust implementation loads the **same hash-bound JSON**,
`add_special_tokens=False`,and all complete vectors match exactly.
Extension SHA`cef9accc…` and interpreter/artifact hashes are recorded.
Added-token matching is exercised by the literal-marker case.

| Case | Role | UTF8bytes | Actual native IDs | Capacities |
|---|---|---:|---:|---|
| short |screen|125|22|0,21,22,189|
| long |screen|5108|1047|0,1046,1047,5172|
| unicode |untimed held-out|162|38|0,37,38,226|
| special |untimed held-out|152|25|0,24,25,216|
| empty |untimed raw edge|0|0|0,64|
| boundary |untimed held-out|122|35|0,34,35,186|

1167unique-position ID values(4668bytes u32le) across six deterministic vectors,
not independent random samples. All22capacity/guard checks reproduce the
appropriate complete-vector prefix,including zero and exact capacity.
24native CPU tokenizer process starts:2full-vector runs+22capacity probes.
No model inference or GPU worker. Compiler/metadata/oracle leaves are separate.

`dory_tokenizer_baseline.run_leaf` uses a nonce-fenced private Windows Job for
every CPU tool/process,including compiler descendants. It bounds process
deadlines/logs,requires exit0/empty stderr/Job active0 and releases owned log
handles. Preparation limits:28native starts at most,15s/native leaf,
60s/build,30s/preprocessing/oracle,10s/version;these are per-operation caps,
not a measured tokenizer latency or a single campaign deadline.
Logs use sampled bounds,not filesystem quotas.
No unowned process was stopped or endpoint contacted.

The success receipt binds34files. Complete native/oracle stdout,all capacity
outputs,input UTF8files,full u32le vectors,macro dumps and preparation failures
remain private and retained;public result contains hashes/counts,not a claim
that a digest comparison alone performed the original equality test.

## Predeclared independent CPU reference controls — not executed

`dory_tokenizer_baseline.control_plan()` canonical sorted compact JSON+LF SHA:
`fd8d92dfee69b896f9d501729fd14871138b46ce14a6cc8c7d426bf3ed1b5401`.
A future clock worker must bind **both**this plan and the raw untimed preparation
receipt/34file identities,including the actual22/1047token vectors.
Case names or old34/1314token serving history labels are insufficient.

- Four fresh CPU workers:short,long,long,short;one reference encoder only.
- Warmup8encodes/worker;8RRquartets/worker,64encodes per batch.
  Early/late4quartet epochs each balance2ABBA/2BAAB;seeded order is in source.
- Maximum8224encodes(8192timed+32warmup),4starts,40s/worker,180s/campaign.
  Batch span0.25–2000ms,total measured CPU spans≤160s. These bounds do not
  guarantee completion at unknown tokenization cost.
- Future native QueryPerformanceCounter only:positive frequency,monotonic
  observations and observed tick≤1µs required. No QPCreadings obtained here.
- Metric:tok_encode using caller-owned preallocated IDs,excluding tokenizer
  load,rendering,IO and request malloc/free. It is **not**whole-request or
  HTTP/engine latency. Record those exclusions explicitly.
- After every batch compare complete IDs to frozen vectors outside timed
  spans;no count-only acceptance. No cached encoder/candidate branch.
- Noise limits:maximum absolute RRreduction≤2%,median≤1%,early/late median
  drift≤5%. Reuse mathematical definitions,**not**old GPUcontrol evidence.
- First identity/ID/guard/clock/timer/noise/cleanup/deadline failure cancels
  later workers. Retain invalid data,no outlier removal,retry or rebaseline.
- Native recorder/clock/budget/Job path still needs CPUqualification.
  `execution_enabled=false`,`candidate_timing_allowed=false` remain sealed.

Only independently valid controls allow interpreting this baseline component
measurement. Even then there is no candidate timing in this campaign.
The existing2ms/usefulness policy applies only to these tested histories:
below2ms in both provisionally closes this narrow tokenizer effort;above2ms
supports eligibility/attribution work,not an inferred speedup.
Real exact-repeat frequency is unknown;synthetic repeats do not measure it.
No partial-prefix tokenization reuse assumed(BPEboundary effects).
Any later cache or candidate timing needs separate G1/controls;G3–G5 before
integration. NR4timing remains deferred and strict physical admission unchanged.

## CPU regression and chronology

From`c/`:

`python -m pytest tests/test_dory_tokenizer_baseline.py tests/test_dory_serving_boundary.py -q`

**21 passed,65 subtests passed in0.80s.**
Checks include default denial,wrong tokenizer rejection before build,actual
renderer/UTF8bounds,full-ID hashing,control balance/bounds/denial,compiler
environment sanitization,nonce fence,actual CPUJob timeout/file release and
CPUreplay of all retained native/oracle/capacity vectors and source identities.
No tokenizer/performance data collection is hidden in those tests.

Preserve preparation failures:

1. An initial exploratory metadata read used Windows' default encoding and
   failed on non-ASCII tokenizer bytes;explicit UTF8fixed the read,not data.
2. The first preparation's native Dory preprocessor rejected missing
   `_FILE_OFFSET_BITS=64`. No tokenizer vector process ran. Retain v1receipt/
   stderr;correct mandatory build flag and create a new v2directory.
   This is a CPUpreparation repair,not a performance retry or edited tokenizer.

## Model,transfer and next step

H-CPU-TOKENIZE is now applicable with independently matched token IDs and
capacity semantics in this scope. Its duration/usefulness remains unknown.
No cache benefit,repeat eligibility,TTFT/decode/VRAMimprovement or Amdahl
fraction is inferred. NO_CHANGEremains installed.

Next minimum step:implement and CPUqualify the bounded **reference-only**
native QPCrecorder and its failure-stop/Job protocol against this seal.
Do not implement memoization or return to the deferred GPUroute.
Transfer source/identity/control discipline via M15/E113–E114 only;recipient
tokenizer/render/NFC semantics require mapping and recipient runs stay deferred.
Full-model/default,real workload gains,matched ceilings,convergence and measured
transfer savings remain unestablished. No integration,promotion or upstream PR.
