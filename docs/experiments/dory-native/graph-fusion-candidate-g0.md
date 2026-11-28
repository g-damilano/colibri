# Exact projection grouping versus CUDA graphs: G0

Final status update: G0 accepted; a default-off, exact packed decode-only G1
grouped-projection prototype is now authorized in the isolated worktree.
Graphs remain deferred. The assessment below records the completed G0
checkpoint; G1 code/build/GPU qualification is a separate gate.

## Outcome and scope

**Rank exact packed projection grouping ahead of CUDA graphs. Stop at G0 in
this isolated workstream; no production code or G1 GPU candidate was added.**
Baseline verified clean at `6b2aa2fb291ac47f486240e76bf2cf6378d6e8af`
in `dory-graphs-reference`. No GPU execution, commit, push, depth/cache change,
weight conversion, or edits in another worktree.

A real grouped kernel depends on the matrix workstream's `c/cuda_bd.cuh`
and `c/backend_cuda.cu`. A chain-side function that merely calls the existing
async matmul several times is not kernel grouping. Copying the dot code into
the chain creates a second exactness implementation, and including the whole
backend helper in the chain creates separate static dispatcher/cache state.
Neither is a high-confidence, cheap implementation under the ownership boundary.
This is an explicit dependency stop, not evidence that grouping cannot help.

## Actual source and external references

Source references below are at the verified baseline:

- `c/cuda_chain.h:20-33`, `c/cuda_chain.cu:2132-2162`: a frame is **stream
  issuing**, not CUDA graph capture. Begin sets `in_frame`; submit records an
  event, optionally waits; finish synchronizes the stream and any copy stream.
  There is no CUDA graph implementation in these frame operations.
- `c/dory_cuda_resident.h:164-235`: one begin/submit per forward-row batch,
  enclosing **all virtual layers and all recurrence loops**. No production
  per-layer/loop wait. Trace callbacks explicitly read back layer states.
  Full logits call `cc_read`, which calls finish then synchronous D2H
  (`cuda_chain.cu:2322-2330`). Timing-only headless forwards add a finish.
- `c/dory_cuda_resident.h:182-205`: FFN gate/up both read the unchanged `g->h`;
  attention Q/K/V/gate likewise all read the unchanged `g->h`. The dependent
  down/output projections cannot join those groups.
- `c/cuda_chain.cu:2334-2350`: consecutive matmuls already advertise unchanged
  input for the backend's quantization cache. This does not avoid float input
  staging in the exact float GEMV. Diagnostic timing markers call into the
  chain between matrices, breaking the consecutive-call sequence condition;
  do not infer production reuse behavior from timing-enabled execution.
- `c/cuda_bd.cuh:1585-1665`: `bd_gemv_f_body` stages float4 inputs per CTA,
  assigns 32-weight units to lanes, preserves its per-lane accumulation and
  XOR reduction tree. `blockIdx.x`, `blockIdx.y`, and `gridDim.x` are embedded
  in the body. `:1900-1925` dispatches generic single-row and fixed-format
  multi-row kernels (113/114), with shared-memory constraints and a grid cap.
- `c/backend_cuda.cu:5300-5398`: tensor metadata, device context, block-format
  dispatch and native-F32 dispatch are backend-private. Shape plus tensor-dev
  access does not expose all block decoder table/dispatch state to the chain.
- `c/dory_cuda_attention.cuh:9-25`: FFN scales gate and up separately before
  the existing SiLU expression; attention divides by `1 + exp(-scaled_gate)`.
  Do not replace either with a convenient generic GLU epilogue.

External sources inspected, not benchmark results for this engine:

1. [vLLM Dory at 75fc05a53a366068f534a61ab3ee6b50485419f2](https://github.com/vllm-project/vllm/blob/75fc05a53a366068f534a61ab3ee6b50485419f2/vllm/model_executor/models/dory.py):
   `QKVParallelLinear` groups QKV, `MergedColumnParallelLinear` groups FFN
   gate/up; attention gate remains separate. Its `packed_modules_mapping`
   and loader describe stacked shards. This validates independence, **not**
   FP64-normalization parity or our packed-format dot exactness.
2. [ExactLoop, arXiv:2611.05150v1](https://arxiv.org/html/2611.05150),
   sections 3 and 5.6: Ouro loop submission count 6 -> 3 changes batch-1
   TPOT 16.2 -> 16.3 ms. QKV and gate/up grouping reduces seven GEMMs to four,
   reports 6-12% throughput benefit and 12% decode GPU-time reduction in its
   qualified configurations. It explicitly does **not** establish bitwise
   grouping on L40S. Its cuBLAS/bf16/GPU-specific evidence is not a gain
   prediction or exactness certificate for our packed float GEMV.
3. [llama.cpp ggml-cuda.cu at 2881150433e320c3167fd54745d37b993863da2c](https://github.com/ggml-org/llama.cpp/blob/2881150433e320c3167fd54745d37b993863da2c/ggml/src/ggml-cuda/ggml-cuda.cu):
   `ggml_cuda_graph_update_required` compares node properties and source
   pointers/shapes/strides; graph executable update can fall back to destroy/
   instantiate. Pool frees invalidate captured graphs; capture is guarded
   against concurrent cuBLAS handle destruction. These are important lifetime
   and invalidation patterns, not drop-in chain integration.

## Ranked engineering plan and cost

| Rank | Candidate | First useful scope | Cost/risk |
|---|---|---|---|
| 1 | Descriptor-based packed projections, no weight concatenation | Decode `S=1`, gate/up first; then QKV, optionally attention gate | Medium: shared dot-body refactor, backend metadata/format validation, optional chain ABI tail, exact tests |
| 2 | Graph replay of stable decode topology | One request state, tracing/timing off, persistent scratch | High: mutable parameters, topology regimes, capture safety, cache/lifetime accounting |
| 3 | Logits readback synchronization cleanup | Separate measured readback experiment only | Low/medium, likely small: unavoidable CPU logits dependency remains; nonblocking chain stream must be explicitly ordered |
| Reject | Merge recurrence-loop submits | None | Already one frame per forward, so no such submits to remove |

Suggested rank-1 integration:

1. Matrix owner extracts **unchanged** float-dot body with explicit logical
   block index and block-count parameters. Existing single-matrix entry points
   use those same parameters; this is essential because grouped global
   `gridDim.x` must not change a projection's grid-stride assignment.
2. Backend accepts a bounded host group of original tensor handles and separate
   output device pointers, common input and row count. It validates all
   members before launching. Metadata carries original packed pointer,
   format, input/output sizes, row words and decoder-table information.
   No permanent duplicate/expanded/concatenated weights; no output scatter
   kernel needed with separate destinations.
3. Map CTA ranges to projections; retain each projection's original logical
   CTA count and local output rows. First version can group compatible
   float-format dispatch families, with explicit not-taken status **before**
   any launch. Mixed 113/114 groups must be supported deliberately or remain
   the original independent calls; never reinterpret one as the other.
   A runtime-format branch can be block-uniform, but may lose the currently
   useful fixed-format specialization. Compare both approaches later.
4. Add an optional size-checked function pointer **at the ABI table tail**,
   wrappers, and resident helper for grouped matrix counters. Old DLLs remain
   on independent exact calls. A partially launched failure is a failure,
   never a signal to retry the group. Backend owns metadata lifetime until
   stream completion; passing pointers to temporary host arrays is unsafe.
5. Initially leave every existing norm, scale, gate, RoPE, attention, residual,
   and FP64 reduction untouched. Preserve float activation and exact original
   dot expressions/reduction tree; exclude native-F32 or other dispatcher
   families until they have their own identical-body implementation and tests.

**Input staging is not automatically shared by grouping.** A CTA-range union
still stages `x` once per original CTA; it saves launches and may improve tail
utilization, not all input reads. Gate/up-in-one-CTA staging could reuse the
input but needs two output accumulators/weight streams and may increase
register pressure. Do not combine that additional optimization with the first
exact launch-grouping test. Weight bytes and logical matrix work are unchanged.

## Amdahl and realistic claim boundaries

Existing `packed-weight-arena-acceptance-cupti.json` decode summary has 15488
kernels/8 forwards = **1936 kernels/token**, 769 matrix kernels/token, active
union/ROI 0.825501, and matrix duration 164.079/194.341 ms (~84.4% active).
Its trace-free median is 35.0787 forwards/s, not a new measurement here.
The older baseline/specialization JSONs still describe 2128 kernels/token;
do not mix those counts with the short-attention/arena checkpoint.

- Let nonkernel ROI fraction be `h = 0.1745`. Eliminating all of it gives
  `1/(1-h) = 1.211x`, an **unattainable upper bound**, not a graph forecast.
  It includes D2H, scheduling, waits and trace effects. Graph replay neither
  removes kernel execution nor the full-logit CPU dependency.
- Matrix work is approximately `(1-h)*0.844 = 0.697` of traced ROI. Even a
  hypothetical 10% matrix-time reduction gives `1/(1-0.0697) = 1.075x`;
  grouping does not imply that reduction. Use measured candidate durations.
- The present 96 attention + 96 FFN virtual-layer schedule accounts for
  `96*5 + 96*3 + 1 = 769` matrix launches/token. QKV plus gate/up grouping
  would reduce that to `96*3 + 96*2 + 1 = 481` (288 fewer, ~14.9% of all
  current launches). Adding attention gate to QKV would yield 385 matrix
  launches (384 fewer, ~19.8% of all launches). These are **schedule counts
  only**, assuming one kernel per group and unchanged other stages, not
  predicted runtime reductions. Generalize by metadata, never hardcode 96.
- Runtime launch API duration overlaps GPU execution/backpressure. Multiplying
  saved launches by traced API median and adding to GPU savings is invalid.

## Why graphs are not a cheap fallback

Mutable values are presently passed by value into kernels:

| Value/regime | Baseline location | Required graph handling |
|---|---|---|
| Token ID, row embedding offset | `dory_device_forward_rows` embedding loop | Update node args or stable device token array; never replay the captured token |
| Absolute RoPE row | `CcRope.cs_off = pos*hd` | Update both Q/K RoPE node args or persistent dynamic parameters |
| Absolute position and visible count | `CcDoryAttention`, host dispatch | Update position, first/visible, sizes, and grids without changing arithmetic |
| Attention topology | `visible<=64` and shared memory <=32768 | Separate fused/three-stage regimes; 64 -> 65 changes node count |
| Score-grid extent | `ceil(visible/64)` | Update grids at 64-position boundaries, even after short-path cutoff |
| Window saturation/ring wrap | `first=max(0,pos+1-window)`, cache row `pos%cap` | Absolute RoPE still advances; ring slot, first and position must remain fresh |
| Rows/headless/logits/trace | Row batch and `need_logits`, trace callback | Separate graph keys; initially reject traces and timing markers |

Full-context and sliding layers coexist: after the sliding window saturates
its visible count can be fixed, but global layers still grow. Windows <=64
can remain on the fused path after ring wrap. Capacity shorter than window
uses full-context addressing. Do not force all positions to one attention
path or pad reductions to a new size/tree merely to simplify capture.

Recapture-and-`cudaGraphExecUpdate` every token still runs the host schedule;
measure its cost against saved launches. Per-node updates across many virtual
layers may also eat the saving. A persistent device parameter buffer reduces
updates but requires new kernel interfaces and explicit producer ordering.
Do not cache one graph per absolute position: memory and capture costs grow
with context. For any proposed cache, report captures, updates, update failures,
reinstantiations, hits, eager fallbacks and bytes.

Warm module loading, shared-memory attributes and backend scratch allocations
before capture. Audit backend tensor caches, async allocation/free and
device selection for capture safety; disable timing capture initially.
No `cc_read`/finish or host trace callback inside capture. Scope executables
to a request state's scratch/KV pointers and model's physical tensors, not
just the current global device context. Destroy/invalidate on state free,
reserve/reallocation, model unload, device loss/shutdown, and any backend
scratch retirement. Preserve independent per-loop/last-loop cache semantics,
prefix restore, cancellation and multi-state interleaving.

Amortization gate: if capture/instantiate costs `C`, per-token update/upload
cost `U`, and saved submission critical-path time `L`, replay only helps after
`N > C/(L-U)` when `L>U`. Publish cold first-token and warm sustained results;
short/cancelled requests may never amortize. Replay still needs the final
logit readback dependency. An async pinned D2H optimization must wait after
the copy on the chain stream, not rely on legacy default-stream behavior.

## Validation gates and commands

No GPU tests were run by this workstream. Parent owns the GPU queue.
No performance or exactness improvement is claimed.

For a future grouped candidate:

- Bitwise compare every group output to the retained independent calls before
  pointwise ops, with same input rows, format, compilation target and flags.
  Include mixed Q5_K/Q6_K (113/114), unequal Q/K/V widths, partial output
  tiles, native-F32 rejection, invalid dimensions/device/bounds/aliasing,
  old ABI and unsupported-family not-taken behavior.
- Then compare complete final logits and layer traces for loops 1/4 and both
  cache modes. Test rows 1/2/4/8 plus tails; keep last-loop's existing serial
  restriction and startup `GQ_EXACT=1`, `COLI_CUDA_F32T=0` contracts.
- Test cache evolution/continuation, window-1/window/window+1 and ring wrap,
  positions 0/63/64/65 (zero based), long full attention and prefix restore.
  Graph tests also need changing token IDs, headless -> logits transitions,
  interleaved states, capture failure and invalidation before free.
- Measure timing-disabled alternating A/B runs using identical checkpoint,
  tokens, capacity, depth/cache/batch, warmup and complete-vector hashes.
  Report cold setup separately. Short G1 must pass exactness before throughput.
  Profile only after trace-free benefit; unchanged logical weight bytes and
  matrix counts must not be advertised as reduced DRAM traffic.

Useful host-only regression command (from this worktree's `c` directory,
with a real Python installation; no GPU):

```powershell
python -m unittest discover -s tools -p test_dory_activity_analyze.py
python -m unittest discover -s tests -p test_dory_attention_context_run.py
```

Existing GPU runners for the parent to adapt after a candidate exists:
`c/tools/dory_backend_accept.py`, `dory_activity_run.py`,
`dory_attention_context_run.py` and `dory_compare_logits.py`.
The context runner currently only accepts attention/arena selectors, so it
must not be presented as already supporting a grouping/graph selector.

Checks actually executed here: `git status --short` (clean before work),
`git rev-parse HEAD` (baseline above), source inspection, and PowerShell
`ConvertFrom-Json` extraction of the archived CUPTI summaries. `python` failed
because the environment resolves to the Windows Store stub; no Python tests
are marked passed. Documentation-only diff checked with `git diff --check`.
