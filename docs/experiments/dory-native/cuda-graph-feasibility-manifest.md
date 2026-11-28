# CUDA graph feasibility: single-row Dory mutation/lifetime manifest

## Outcome

**Stable-pointer capture looks source-feasible after warmup, but the current
interfaces require hundreds of node argument updates per decode token, not a
few shared scalar updates.** Do not implement full-token graphs on the
assumption that token/position are already device-resident graph inputs.
First discriminate correctness and argument-update cost in one attention island.

Inspected actual main revision
`1af3c5d520790325569f32a3d5819bd95fb7194b`, not the isolated grouped branch.
The inspected source paths had no working-tree diff against that revision.
Main has serial packed decoder selectors, **not grouped projections or graph
operations**. This document is source-only: no compiler, CUDA calls, GPU,
benchmarks, downloads, source/test changes or frozen-manifest changes.

Scope: `dory_device_forward_rows(..., rows=1, ...)`, exact stored block
matrices, fixed model/depth/cache/capacity, diagnostics off. Initially constrain
matrix formats to the warmed 113/114 float dispatch. Other formats and
multirow dispatch require their own capture audit.

## Actual boundary and kernel argument inventory

`c/dory_cuda_resident.h:164-235` begins one frame for **all virtual layers and
loops**, submits once, then optionally reads logits. `cuda_chain.cu:2132-2162`
only sets frame state, records an event, and optionally synchronizes. It does
not record CUDA graphs. `ColiCudaChainOps` exposes neither graph handles nor the
private `CcCtx::stream`; `dev_addr` exposes buffer addresses, not that stream.
A future capture/update facility therefore needs backend-owned stream access,
node bindings and versioned lifetime management; it is not an engine-only
switch around `cc_begin/cc_submit`.

Pointers below name device addresses (`CcBuf::d` or resident tensor storage).
Values are per-token mutable only where explicitly marked; many buffer
**contents** change while their kernel pointer arguments remain fixed.

| Operation / launch | Actual arguments and geometry for S1 | Changes on next token |
|---|---|---|
| Embedding, `backend_cuda.cu:3504-3525` | `dory_embedding_k(w_row, tab, g->h, type, width)`; grid `ceil(d/4096)`, block 256, shared 0 | **`w_row` pointer**, derived on host as `weights + token*row_words` (F32 uses `token*I` words). Others fixed. |
| Recurrence input copy, `cuda_chain.cu:2195-2211` | `cc_copy_k(g->input, g->h, n=d)`, block 256, grid clamped 1..256; or D2D `cudaMemcpyAsync` if size/selector chooses it | Nothing in arguments; source contents change. Copy selector/type must be fixed in graph key. |
| Loop-boundary add, `:3098-3118` | `cc_ew_k(y=h,a=h,b=input,c=null,e=null,CcEw{op=ADD,n=d,...})`; grid `ceil(d/256)`, block 256 | Nothing in arguments. |
| Exact packed matmul, `:2334-2350`, `backend_cuda.cu:5300-5308`, `cuda_bd.cuh:1934-1992` | Generic or packed/fixed `bd_gemv_f_*`: `(y,x,W,tab,fmt,I,O,rowWords,S=1,nr=1)`; block 256, grid `(min(ceil(O/8),1024),1)`, shared `bd_gemv_f_smem(I,1)` | Nothing for fixed model/state/layer. Kernel function depends on startup selectors/format, not position. Includes final head projection. |
| Q and K RoPE, `cuda_chain.cu:2549-2553` | `cc_rope_k(x,cs,*CcRope)`; block 64, grid `ceil(nseg*(hd/2)/64)`; Q `nseg=H`, K `nseg=KVH`; offsets/strides fixed except below | **`CcRope.cs_off=position*hd`**, in each of two separate nodes per attention layer. `cs` profile pointer is fixed per physical layer. |
| Dory norm, `:2395-2407`, `dory_cuda_kernels.cuh:146-154` | `(x,y,width,x_stride,y_stride,eps)`; grid `rows`, block 256, shared 0; template NV selected by width | Nothing. S1 hidden/FFN/output norm rows=1; Q/K norm rows=H/KVH, not 1. |
| Dory point, `cuda_chain.cu:2482-2498` | `dory_point_kernel(y,a,b,sc,tc,*CcDoryPoint)`; grid `ceil(n/256)`, block 256 | Nothing. Modes 0/1/2, widths, n, offsets and physical-layer scale pointers are fixed. Null b/tc stay null where unused. |
| Dory residual, `:2409-2424`, `dory_cuda_kernels.cuh:156-164` | `(residual,branch,alpha,y,width,stride,eps)`; grid rows=1, block 256; template NV selected by width | Nothing in arguments. Device contents of h/branch change, alpha does not. |

**Correction to earlier high-level notes:** the host embedding wrapper accepts
`token`, but the launched embedding kernel does **not**. Updating a nonexistent
kernel token argument would replay the old weight row. Its adjusted `w_row`
pointer is the one token-dependent pointer in this narrow forward.

All matrix/output offsets are zero for S1; final head x offset `(rows-1)*d`
is zero too. `rows>1` final-hidden-row compaction does not occur here.
RoPE tables already contain all absolute positions up to state capacity.

## Attention: consumed arguments, grids and regimes

Source: `cuda_chain.cu:2500-2546`, `dory_cuda_attention.cuh:27-97,104-170`.
All q/k/v/KV/scores/output base pointers and CcDoryAttention fields other than
`position` remain fixed in S1: H, KVH, hd, cap, window, sqrt_hd and all offsets.
Host derives `first=max(0,position+1-window)` when window>0, otherwise 0;
`visible=position+1-first`. No separate KV-row pointer is passed: kernels
calculate cache row `position%cap` and historical row `t%cap`.

| Kernel | Mutable fields actually consumed | Geometry |
|---|---|---|
| Fused attention | `p.position`, `first`, `visible` | grid H, block 256; dynamic shared `4*(hd+visible)` |
| Scores | `p.position`, `first`, `visible` | grid `(H,ceil(visible/64))`, block 256; shared `4*hd` |
| Softmax | **`visible` only** | grid H, block 256, shared 0 |
| Values | **`first`, `visible` only** | grid `(H,ceil(hd/256))`, block 256, shared 0 |

Softmax uses `p.cap/p.score_off` but not `p.position`; values uses KV/score/out
offsets, cap/head geometry but not `p.position`. Their captured unused position
field need not be refreshed for this exact kernel version. Scores commits
current K/V; values executes after it on the stream. Fused attention instead
reads current K/V directly while committing the cache. Preserve dependencies.

- With fused selector enabled, `visible<=64` **and**
  `4*(hd+visible)<=32768` selects one fused node, otherwise three nodes.
  At zero-based position 63, full attention sees 64 keys; position 64 sees
  65 and changes topology. This is the **visible 64->65** transition, not
  position 64->65. A large hd or selector 0 can prevent fusion even earlier.
- Full-context layers have `first=0`, `visible=position+1` until capacity.
  Their three-stage score grid changes on every crossing of a 64-key tile;
  all three attention nodes still need new visible arguments between crossings.
- Sliding uses a ring only if pattern S **and** window<state capacity.
  Otherwise the caller sets window=0 and uses full-context addressing.
  At saturation visible becomes window; afterwards first advances every token.
  If window<=64 and shared fits, fused topology persists through ring wraps.
  If window>64, scores and values require updates each token; softmax then
  needs none because visible is constant.
- Ring wrap itself does not change node count, base pointers or score grids
  after saturation. It changes addresses computed inside kernels from fresh
  position/first. Absolute RoPE continues increasing. Full and sliding layers
  may be in different regimes during the same forward.

Do not cache one graph per absolute position or force padding/another attention
path to stabilize capture: either grows setup/storage or changes the numerical
execution being qualified.

## Nodes and update count: bounded by architecture, not cheap constant size

Count launches, not chain `g_st.ops` (some helpers increment those twice).
Let A be virtual attention layers, F virtual FFN layers, L executed recurrent
loops, and C=1 if the recurrence-input copy occurs, otherwise 0. One norm,
point or residual helper launches one kernel; exact S1 GEMV launches one.

For a logits-producing token, excluding submit-event/readback outside capture:

`N = 1 embedding + C copy + 3L loop-boundary ops + 6F + 14*A_short + 16*A_long + 2 head ops`.

The copy is a memcpy node rather than kernel if the copy-kernel path is off.
For the archived A=F=96, L=4, C=1 schedule: **1936 short-path nodes**,
**2128 all-three-stage nodes**. Headless removes two head nodes. Mixed regimes
lie between these counts. These are source counts, not new profiling results.
Serial packed extraction changes the kernel implementation, not this count.

Required distinct node updates for arbitrary next token ID:

`U = 1 embedding-pointer update + 3*A_short + 5*A_growing_long + 4*A_saturated_long_sliding`.

Each attention layer needs two RoPE updates. Short attention adds one node;
growing long attention adds three; saturated long sliding adds scores/values.
Several fields of a node can be patched in **one** node-update call. Fixed
matrix/norm/point/residual/copy nodes do not need reissuing or updating.
For 96 attention layers this is **289..481 node updates/token** (385 if all
are saturated long sliding), not 1..3 updates. Repeated token IDs can skip
embedding-pointer changes but do not remove the position-dependent updates.

A device parameter block could reduce host updates, but existing kernels read
by-value structs/derived geometry. It requires new interfaces and a fresh
arithmetic/geometry qualification; it is not existing functionality.
Whole-graph recapture plus `cudaGraphExecUpdate` would still run the host
emission schedule and must not be counted as free single-call replay.

## Allocation, synchronization, wrapper state and capture blockers

- `dory_device_init` (`dory_cuda_resident.h:56-152`) allocates scratch/KV/scales/
  RoPE and uploads tensors before forwards. Its many `cc_finish` calls and
  pageable temporary host uploads are **initialization**, not token hot-path
  work; do not capture initialization.
- `bd_table` (`backend_cuda.cu:1820-1829`) lazily cudaMallocs/uploads a table
  under a mutex. Packed upload normally initializes it already. Confirm
  initialization on the exact model/context before capture. Exact packed S1
  bypasses integer prequant/MMQ/GEMM scratch paths; the selected float launch
  has no per-token allocation. Do not generalize to native-int8 split-K,
  nonexact or multirow dispatch with async allocations.
- `bd_smem_raise` (`cuda_bd.cuh:1764-1768`) may call cudaFuncSetAttribute once
  per device/kernel family above 48 KiB. Warm every selected kernel variant.
  `coli_launch` (`backend_gpu_compat.h:216-245`) lazily probes PDL/device/PTX
  attributes per translation unit/device and may use cudaLaunchKernelEx with
  programmatic stream serialization. Preserve/audit that launch attribute in
  captured/updated nodes; do not assume every wrapper uses plain <<<>>>.
  Norm/residual and embedding use raw launch syntax. Warm both attention
  topologies and required width/format variants outside capture.
- `cc_preload` (`cuda_chain.cu:3859-3867`) and backend module preload inspect
  representative function attributes; this is not proof every eventual
  attention/PDL variant is warmed.
- Every `live()` (`:103-107`) selects the device; `cc_matmul` performs CPU
  unchanged-input bookkeeping and backend selection. These calls are host
  actions, not replayed graph nodes. Narrow exact dispatch does not consume
  quantized activation snapshots, but replay must not falsely preserve them
  if mixed with other backend calls.
- `cc_read` (`:2322-2330`) calls finish (stream and possibly copy-stream sync)
  then synchronous D2H. Keep submit event, readback, finite-logit check and
  necessary CPU-logit dependency **outside** the captured interior. Traces
  read h after each layer; timing uses events/query/elapsed-time plus host
  counters. Initial graph eligibility must reject both.
- Capturing emissions does not execute them. Calling the complete current
  forward routine during capture would still increment host position/counters
  and run its readback path. Separate construction from logical execution;
  advance position, mark failure/loss, validate bounds and update frame/matrix
  counters once per actual accepted forward, not once per capture.
- The ops table has no graph ownership ABI or stable node-to-logical-op binding
  map. Repeated identical kernel function pointers across 96 layers are not
  sufficient bindings. Future bindings must record virtual layer/op identity,
  parameter layout, geometry and executable generation.

## Owners, invalidation and semantic rewinds

| Owner | Captured references / required handling |
|---|---|
| Model + backend device context | Tensor weights/borrowed arena slots, decoder table, kernel module/functions, physical shapes. Invalidate before tensor/arena/table/module free, model reload, device context shutdown/loss or relevant selector/kernel-version change. |
| DoryDeviceState | h/input/branch/q/k/v/gate/up/attn/scores/logits, alpha/gs/us/qs/os, cs[2], keys/values/cap arrays. Bind to a state generation; invalidate before free/reserve/reallocation. No normal S1-forward allocation replaces these. |
| Virtual schedule/cache mode | `dory_physical` and `dory_cache_slot` (`dory.h:285-295`) fix repeated weights and either per-loop KV or last-loop aliases. Keep exact sequential dependencies for reused slots; a graph is not a license to parallelize loops. Depth/pattern/profile/cache/capacity changes require rebuild/key change. |
| Host token/stack params | Captured launch values are copies, not live references to the host's next token or stack `CcRope/CcDoryAttention`. Persistent update records/argument storage must survive update calls as required; never pass stale stack pointers as device inputs. |
| Reset / prefix prepare | `dory_state_reset` (`dory.h:365-370`) changes position without clearing KV. Prefix restore (`dory_prefix.h:170-197`) copies h/sliding rings on the chain stream then rewinds position. If forward-buffer addresses stay unchanged, content restore alone does not require graph destruction, but all position/regime updates and stream ordering remain mandatory. Conservative cache invalidation is acceptable. |

Prefix snapshot resize allocates its **snapshot** buffers, not the live
forward KV buffers (`dory_prefix.h:137-160`). Excluding prefix operations from
capture avoids falsely binding those independently resizable objects. Capture
construction must not mutate a user's live KV history. Cancellation/interleaved
requests cannot free buffers before completion; one shared per-device chain
context is not permission to reuse another state's executable.

## Smallest concrete future correctness/cost discriminator

**No implementation authorized by this manifest.** If parent later opens a
small graph experiment after regression/publication freeze:

1. Isolate **one actual attention-layer island**, with its real selected packed
   projections, norms, pointwise/residual and KV on private persistent buffers.
   It contains 14 or 16 nodes. Capture without changing kernel arithmetic,
   without tracing/timing/readback and without retaining host position changes.
   Keep the existing embedding row-pointer update as one separately checked
   binding; do not invent a token scalar interface.
2. Compare independent stream execution with replay for two consecutive valid
   positions in one topology, using identical primed histories. Patch exactly
   the two RoPE nodes and one/three attention nodes. Compare complete hidden
   output and modified KV/scores where defined, not just top-1.
3. Then test visible 64->65 by selecting a separately captured compatible
   topology, and a saturated sliding ring-wrap pair without changing topology.
   Test reset/prefix rewind ordering before considering end-to-end integration.
4. Separately measure cold capture/instantiate, host argument-update batch,
   launch, and warm end-to-end island time against ordinary issuing. If even
   this update cost absorbs the saved critical-path submission time, stop.
   Passing an island is only permission to assess the **289..481-update**
   full-token case; multiplying isolated timings is not a throughput claim.

Retain current full-logit synchronization in any end-to-end comparison.
Parent's newer G4 kernel union 120.567/169.195 ms ROI (71.3%) leaves 48.628 ms
without a traced kernel, but it includes more than removable host issue time.
Runtime launch-API union overlaps device execution. Neither value is a graph
savings budget to add to kernel optimizations. The source manifest supports a
small conditional experiment, **not a cheap bounded-argument replay claim**.
