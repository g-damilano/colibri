# Dory production-performance work

## Scope and preserved reference

The installed experimental desktop runtime and `aadc967` numerical evidence
remain the correctness reference. This effort does **not** yet satisfy the
production objective. No production-performance completion or competitive
throughput claim is made. Installed binaries/configuration are not being
replaced during profiling.

## Initial baseline (2026-11-28)

`performance-baseline.json` contains the high-resolution Windows QPC run.
`performance-baseline-coarse-clock.json` retains the preliminary OpenMP-timer
run; that timer had millisecond granularity and is not the preferred evidence.

Workload: original unmodified Q5_K_M GGUF, RTX 5080 / driver 610.88,
one warmup token, then 32 teacher-forced synthetic token IDs, context capacity
256, FP32 exact-block-decoding path, no sampling or depth reduction.
This is **serial full-logit forward throughput**, not batched prefill, sustained
long-context decode, TTFT or end-to-end agent throughput.

| Loops / cache | tok/s | mean interval | matrix API time | calls/token |
|---|---:|---:|---:|---:|
| 1 / per_loop | 32.98 | 30.32 ms | 85.42% | 289 |
| 4 / per_loop | 12.72 | 78.59 ms | 85.48% | 769 |
| 1 / last_loop | 33.52 | 29.84 ms | 85.52% | 289 |
| 4 / last_loop | 12.92 | 77.41 ms | 85.47% | 769 |

Four-loop per-loop sends 10,233,856 bytes of activations H2D and returns
11,927,552 bytes D2H **per token**. These counters are derived from actual
matrix API shapes and its source-defined blocking copies, not CUPTI bus
measurements. The matrix timer includes launch, copies and blocking result
wait; it does not isolate kernel execution. The 289 unique matrix tensors
occupy 2,992,046,080 bytes on the device regardless of recurrent depth:
physical recurrent weights are already shared.

At four loops, logical matrix accesses total 6,835,240,960 bytes/token.
The quotient of logical bytes and wall time is ~87 GB/s; this is **not measured
DRAM bandwidth** (cache behaviour and decoder work are not accounted for).
Sampled GPU utilisation peaks at 38% in the QPC run. Telemetry averages include
load/warmup and other resident desktop allocations, so they are not steady-state
kernel utilisation or isolated model VRAM measurements.

### Dominant costs and first decision

1. Hundreds of mandatory host round trips between matrix calls; CPU attention,
   gates and norms force activations back to the host. Prioritise a fully
   device-resident chain using existing `cuda_chain.h` / packed-matrix kernels.
2. CPU-side attention and normalisation (~14.5% residual time at this short
   context, without claiming a clean exclusive CPU profile).
3. Every prompt token computes the 131072-way output projection even when only
   final prompt logits are consumed. Defer unused projections, then implement
   genuinely batched causal prefill with independently checked recurrence and
   last-loop semantics. Projection deferral alone is not batched prefill.
4. Sliding layers currently allocate full context KV, rather than a bounded
   window. Implement and validate ring layouts before long-context GPU planning.

These are priorities, not implemented optimisations. Reprofile after each.
Do not infer diminishing returns or a bandwidth roof from these initial runs.

## Architecture audit

Dimensions, tensor shapes, layer pattern, recurrence partitions, dual RoPE
profiles and cache mode already come from validated metadata. Current
restrictions still include:

- maximum four loops in loader/schema/CLI/serve/profile metadata;
- positive input/recurrent/output partitions and a pattern containing both
  local and global attention;
- Q5_K/Q6_K and floating matrix formats only;
- fixed normalization equation/epsilon contract rather than a versioned
  extensible architectural contract;
- CPU-only attention, normalization and KV; token-at-a-time prefill;
- fixed implementation limits and insufficient general overflow/resource tests.

Each restriction must either become metadata-driven with parameterised tests
or remain an explicit supported-feature boundary. NVIDIA's 4B dimensions must
not enter a generic GPU kernel or resource policy.

## Toolchain investigation

`dory_msvc_toolchain.py` downloads only missing compiler packages from the
official Microsoft VS 2022 channel, verifies payload SHA-256, and reuses the
existing Windows SDK. It writes only a private temporary tree: no installers,
registry changes, system PATH changes or compiler redistribution. Microsoft
components retain their separate licence; the script does not grant or accept
licence terms. The prior Build Tools installation remains untouched.

Discovery/download structure was informed by mmozeiko's portable-MSVC gist
`7f3162ec2988e81e56d5c4e22cde9977`; this is a new minimal downloader, not a bundled
copy of that tool. It omits SDK download, MSI execution and cleanup/deletion.
Toolchain versions/official payload hashes are recorded separately.

NVCC 13.2.86 now finds Microsoft C++ 19.44.35230. The first compilation reached
the host compiler but failed `Host compiler targets unsupported OS`. Evidence
and NVIDIA forum reports identify a legacy `VC/Auxiliary/Build/vcvars*.bat`
layout probe, even with `--use-local-env`. Functional adapters now forward to
the actual private compiler/SDK environment. No compiler-version bypass flag
is used. A fresh full backend build is active; compilation and actual kernel
execution are **not yet passing gates**.

### Retained failed experiments

- The first profiler compile used stricter warnings than the repository's
  header-oriented warning policy and failed on inherited unused helpers /
  misleading indentation. Rebuilt with the **same warning policy as Makefile**
  plus `-Werror`: zero warnings.
- The first runtime probe omitted the Makefile's `_FILE_OFFSET_BITS=64`, so
  MinGW `fstat` rejected the >2 GB checkpoint. The GGUF existed and was
  unchanged. Rebuilding with the repository's large-file flag fixed it.
- QPC replaced the coarse Windows OpenMP timer before retaining the preferred
  performance baseline. Raw build/profiler/telemetry logs remain private.

## Reproduction

Build `c/tools/dory_profile.c` with the normal CUDA DLL host flags,
`-I c`, `c/backend_loader.c`, `_FILE_OFFSET_BITS=64`, and
`-ffp-contract=off`; use the qualified backend/runtime privately beside it.
Run:

```text
python c/tools/dory_profile_run.py --engine <profile-executable> \
  --model <original.gguf> --scratch <new-private-directory> \
  --out <structured-results.json> --context 256 --tokens 32
```

The runner records source/binary/checkpoint hashes and all four depth/cache
cases. Extended repeated runs, equivalent reference comparisons, TTFT/ITL
distributions, steady-state bandwidth/device-event profiles, hardware-informed
bounds, long contexts and agent latency remain outstanding.
