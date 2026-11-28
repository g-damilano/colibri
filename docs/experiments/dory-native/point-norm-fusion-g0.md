# Point/norm fusion: bounded source-only G0

## Decision

**Point/norm fusion is now the highest-ranked fresh discriminator: admit a
small, default-off correctness gate, not production fusion or a speedup claim.**
The three boundaries below are genuinely unfused. Residual normalization and
interpolation are already fused and are **not** a new opportunity.

Prefer **Q per-head norm -> scale** for the first discriminator: it retains
the existing head-CTA geometry, avoids `expf`, and changes only the norm store
epilogue. Then independently discriminate mode-1 FFN point -> norm, followed
by mode-2 attention gate -> norm. Do not bundle all three into one first
performance experiment. This is lower interface/lifetime complexity than full
graphs, but a smaller and uncertain payoff than launch counts alone suggest.

Latest parent-supplied grouped G2 result supersedes the earlier queue ranking:
all 12 primitive GPU bitwise cases passed, but balanced same-build depth-4
per-loop tests regressed at histories 32 (30.9643 ->28.9086 tok/s, -6.64%) and
1025 (25.3855 ->24.0201, -5.38%). All four pair contrasts were negative
(-6.85%, -6.42%, -4.19%, -6.55%); complete final hashes matched.
Chain ops dropped 384/token with unchanged logical matvec counts.
**Grouping is rejected at G2**, not a promising predecessor: cancel its
expensive matched control, packed combination and G3/G4. This is also direct
evidence that removing hundreds of launches is not itself a performance win.
Those measurements were supplied by the parent, not executed in this review.

No compile, GPU call, benchmark, download, test execution, source edit or
commit was performed. Only this report is added. Existing G1-G5 passes belong
to the serial-packed baseline, not these proposed fusions.

## Source identity and evidence

Inspected the main workspace. At inspection `HEAD` was
`9809623ade7b785dde93fcd39e540294d2b3c39f`; `git diff
1af3c5d520790325569f32a3d5819bd95fb7194b --` the four source files below
was empty. Thus the inspected kernels/schedule match the requested consolidated
source, despite subsequent repository history. No external research was needed.

| Evidence | Finding |
|---|---|
| `c/dory_cuda_resident.h:182-186` | FFN gate/up matrices -> mode 1 point -> separate in-place norm of width `m->f` -> down matrix |
| `c/dory_cuda_resident.h:190-195` | RoPE -> separate Q and K per-head norms -> separate mode 0 Q scale; Q scale is **after**, not before, norm |
| `c/dory_cuda_resident.h:199-205` | Attention -> mode 2 gate -> separate in-place norm over **all** `q=nh*hd` -> output matrix |
| `c/dory_cuda_attention.cuh:9-25` | Point kernel is separate; FP32 intrinsic arithmetic and `expf`, with one element per thread |
| `c/dory_cuda_kernels.cuh:16-76,146-153` | Norm: one 256-thread CTA per row, FP32 squared values, FP64 lane/warp sums, register-retained or reread path |
| `c/dory_cuda_kernels.cuh:78-140` | Residual already fuses residual norm, branch norm, FP32 alpha interpolation and mixed-output norm |
| `c/cuda_chain.cu:2395-2424,2482-2498` | Norm/residual/point adapters validate geometry, ranges and aliases and launch independently; no hidden point/norm fusion |
| `c/dory.h:285-301,455-509` | Virtual-to-physical mapping and reference operation ordering; loop-end normalization remains an additional operation |

The extra recurrent-loop-end norm at resident line 209 is **not redundant**:
normalizing an already normalized FP32 vector again can change it. Likewise,
do not remove/reassociate loop-entry add+norm or fold branch normalization
algebraically into the residual. They are outside this discriminator.
The final logits scale has no following norm and is not a point/norm target.

## Architecture-general launch accounting

Let `P_T(a,b)` count physical indices in `[a,b)` whose pattern is type T,
where attention means either `S` or `*`, and FFN means `-`. Let `L=m->loops`.
From `dory_physical`:

```
F = P_F(0,ni) + L*P_F(ni,ni+nr) + P_F(ni+nr,ni+nr+no)
A = P_A(0,ni) + L*P_A(ni,ni+nr) + P_A(ni+nr,ni+nr+no)
V = F+A = ni+L*nr+no
```

Count launches, not heads, elements or chain operation counters:

| Candidate | Original -> fused launches per occurrence | Saved per S1 token |
|---|---|---|
| Mode 1 FFN activation -> norm | 2 -> 1; one CTA per FFN row | F |
| Mode 2 attention gate -> norm | 2 -> 1; one CTA per full Q-width row | A |
| Q norm -> mode 0 scale | 2 -> 1; one CTA per query **head** | A |
| First two together | 2V -> V for these boundaries | F+A |
| All three | `2F+4A -> F+2A` for these boundaries | F+2A |

For the observed checkpoint, metadata gives `F=A=16+20L`: at L=1,
72 launches saved by the first two /108 by all three; at L=4, **192 /288**.
For L=4 this is 9.92% /14.88% of the short 1936-launch schedule, or
9.02% /13.53% of the all-three-stage 2128-launch schedule. Each original
point/norm helper is one launch even when it contains many CTAs.
Headless versus logits-producing execution does not change these savings.

For `rows=B>1`, savings are per forward **batch**, not B times per token:
`F+A` or `F+2A` launches removed per batch, amortized by B for full batches.
Geometry becomes B CTAs for FFN/attention-output norms and `B*nh` for Q norm.
Last-loop cache mode currently enforces serial rows; do not relax that API
restriction. The formulas do not depend on cache mode, attention context
regime, packed format or a hardcoded 96.

Projection grouping independently removes `F+3A` launches for gate/up and
Q/K/V/gate grouping (384 at L=4); QKV-only grouping removes `F+2A`.
Grouping changes neither the point/norm boundary nor its reduction dimensions.
Their launch savings are structurally additive, but runtime gains are not:
the critical path and host backpressure can change after either candidate.

## Exact arithmetic and storage contract

Use the original 256-thread norm mapping `col=tid+256*k`, original NV
dispatch (1/4/16/32/0), ascending per-lane accumulation, and the unchanged
`dory_cuda_sum` down-shuffle offsets 16,8,4,2,1 plus warp-sum stage.
Do not replace it with CUB, atomics, another block size or a head-wide norm
for the attention-output vector. FP64 sums are over **FP32 rounded squares**,
not FP64 products. Retain epsilon `1e-6f` and the original inverse:

```
mean = float(sum / double(width))
inverse = fdiv_rn(1, fsqrt_rn(fadd_rn(mean, fdiv_rn(eps,float(width)))))
scale = fdiv_rn(1, fsqrt_rn(float(width)))
normalized = fmul_rn(fmul_rn(value,inverse),scale)
```

Preserve upload-time scale expressions at resident lines 110-135, not
recomputed/reassociated alternatives. For each valid element, before reduction:

- Mode 1: `g=fmul_rn(gate,gs)`, `u=fmul_rn(up,us)`,
  `value=fmul_rn(fdiv_rn(g,fadd_rn(1,expf(-g))),u)`.
- Mode 2: `gate=fmul_rn(raw_gate,gs)`,
  `value=fdiv_rn(attn,fadd_rn(1,expf(-gate)))`.
- Q epilogue: reduce original post-RoPE Q; first compute
  `normalized` above, **then** `fmul_rn(normalized,qs[head*hd+col])`.
  The scale array repeats per token row, not per head. Using `qs[col]`
  for every head silently mis-scales Q. Never put this scale inside the sum
  or combine either normalization multiplication with it.

Explicit FP32 registers retain the rounding previously provided by the
intermediate global store/load for normal finite activations. Source similarity
is not a device bitwise certificate: compiler specialization, `expf` lowering,
denormal handling and register pressure require matching target/flags and actual
comparison. No fast math, sigmoid/SiLU substitution, reciprocal approximation,
FP64 point arithmetic or FMA reassociation is admitted. Softmax/attention
arithmetic and cache writes remain untouched.

### Register, parallelism and alias hazards

- Existing FFN point spreads 7168 elements over 28 CTAs per S1 row;
  attention gate spreads 4096 over 16. A same-tree fused norm has **one CTA**
  per row. It serializes 28/16 gate evaluations per lane, may increase registers
  and `expf` latency, and may lose more parallelism than it saves in memory or
  submission. This is the principal performance uncertainty, not just ABI work.
  Existing FFN norm already uses 64 registers/thread in the archived trace;
  no spill-free fused resource usage may be assumed.
- Q norm already has `nh` CTAs (16 here), with no gate activation. Adding the
  scale epilogue avoids the above activation-serialization hazard, making it
  the cheapest first discriminator, not a guaranteed fastest end-to-end choice.
- NV>0: load/compute each owned FP32 point result once, retain it across sum
  and barrier, then normalize/store. No intermediate global tensor is needed;
  no other resident operation observes it between these two launches.
- NV=0 (>8192): do **not** overwrite an input with normalized values and then
  recompute gates from it. A safe bounded-register approach materializes the
  rounded point result in the output, accumulates squares, executes the
  reduction/barrier, then rereads that materialized result for normalization.
  It saves the launch but not all intermediate traffic. Alternatively retain
  the original two launches for these widths, explicitly narrowing scope.
- Preserve exact in-place aliases used by the resident schedule
  (`gate->gate`, `attn->attn`, `q->q`). Reject shifted overlapping rows,
  output/scale overlap, incompatible offsets/strides and invalid ranges before
  launch. Each lane must read all operands for its element before overwriting
  that element. Disallow unqualified broader aliases rather than assuming
  per-element point validation suffices for a row-reduction operation.
- Keep existing public APIs and old-DLL behavior intact. A future internal
  optional tail capability can retain the original two-call path when absent;
  no retry/fallback after partial launch failure. Timing bucket attribution
  must distinguish a fused stage, not double-count point and norm.

For register-retained paths, eliminating intermediate store+read avoids about
`8*width` logical bytes per boundary occurrence; this is not measured DRAM
traffic. All three at L=4 imply about 11.25 MiB/token of such logical traffic
(`8*(96*7168+2*96*4096)`), often cache-resident. Weight and KV bytes do not
change. Wide materialized fallback does not realize this full traffic saving.

## Amdahl limits and predicted value

The parent-provided current short diagnostic is approximately 120.565 ms
summed kernels, norm 9.729 ms, residual 12.296 ms, point 2.804 ms, kernel
active/ROI 0.713. The first archived short trace in
`fast-combined-g4-acceptance-cupti.json:210-350` has residual 12.298623 ms
(small repeat/aggregation difference), FFN NV32 norm 4.113109 ms, NV16 norm
2.876802 ms, NV1 norm 2.739095 ms and point-kernel-only 2.771854 ms over
eight forwards. NV16 includes attention-output **and loop-boundary** norms;
NV1 includes Q **and K**. Aggregate point includes loop adds and final scale.
Do not attribute those entire groups to this candidate.

With nonkernel time and other kernels fixed, generously deleting **all** norm
and point time would remove only ~10.4% of kernel sums, ~7.4% of traced ROI:
`1/(1-0.713*(9.729+2.804)/120.565) ~= 1.080x`.
That is already an impossible operation-deletion bound for fusion, which must
still execute the gates, reduction and final scaling.
An even more targeted generous bound for modes 1+2 uses
`4.113109+2.876802+2.771854=9.761765 ms`, still including untargeted work:
~8.10% kernel sums /5.77% ROI, or **~1.061x**.
For all three, adding at most half the NV1 norm time (identical Q/K launch
counts, but not proven identical durations) gives a rough, non-rigorous
~1.070x deletion scenario. Use the all-norm+point bound when a strict
aggregate ceiling is needed.

The attractive norm+residual 18.3% share is **not** this opportunity's ROI:
residual is already fused and untouched. The 28.7% nonkernel ROI is not free
or necessarily host-removable. Kernel sums versus union and trace overhead
also prevent these arithmetic scenarios from being hard untraced TPS bounds.
Do not add saved launch API duration to kernel savings; they overlap.

**Planning hypothesis, not a measurement:** expect low-single-digit overall
benefit if useful (roughly 0-3% as a screening expectation), with zero or
negative gain entirely plausible for one-CTA gated variants. No positive
lower bound is defensible. Q epilogue is low/medium engineering cost; gated
fusion is medium because of NV variants, `expf`/register resources, aliases
and validation. Full graphs remain higher cost: 289-481 mutable nodes/token,
topology/lifetime/invalidation work. Fixed point/norm fusion removes no such
mutable updates, but needs none of its own. With grouped G2 now rejected, this
is the highest-ranked fresh discriminator. Graphs remain deferred; this report
does not authorize either full-token graphs or a graph-island implementation.

## Cheapest focused discriminator (proposed, not executed)

1. **First, Q epilogue only:** one synthetic focused GPU harness compares
   original Q norm + point mode 0 against fused Q norm/scale, byte-for-byte,
   including scratch guards. Test multiple heads with deliberately distinct
   scales per head, `rows=1/2`, in-place and out-of-place, width 256 and an
   odd/tail head width. Include zeros, signed zeros, tiny/large finite inputs.
   A source/index review alone is insufficient. Stop on the first mismatch.
2. Reuse that harness independently for modes 1 and 2, using exact original
   point -> norm as oracle, not a host approximation. Include widths around
   dispatch boundaries (255/256/257,1024/1025,4096/4097,8192/8193), actual
   7168/4096, zero/mixed-sign gates and large positive/negative gates, varying
   scales, rows/tails and canaries. Initially retaining the two-launch >8192
   path avoids a new fallback algorithm. Capture register/local-memory
   resource changes only when the parent admits compilation/profiling.
3. Only after a primitive bitwise pass, compare complete final logits and
   layer outputs against consolidated serial-packed at unchanged loops 1/4,
   both cache modes, short and long/wrapped histories, plus continuation and
   headless->logits. Required final thresholds remain max abs <=1e-3,
   RMSE <=1e-4, cosine >=0.99999999, exact top-1; prefer byte equality.
   Preserve original weights, depth, context, precision, KV/prefix semantics
   and public APIs. Do not use tolerance to excuse an avoidable tree change.
4. First timing screen is one selector at a time, alternating trace-free
   retained-baseline/candidate runs with identical token histories and frozen
   grouped setting. No broad factorial or CUPTI campaign before a credible
   trace-free benefit. Verify the predicted launch delta only afterward.
   Stop gated fusion on neutral/negative reproducible performance rather than
   broadening into altered reductions or residual algebra.

**Admission:** yes to this bounded future primitive correctness gate; no to
implementation/default changes now. No new numerical or performance pass is
claimed by this G0 report.
