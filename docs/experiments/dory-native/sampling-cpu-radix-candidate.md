# Exact CPU probability sorting: opt-in candidate

2026-11-28; isolated worktree based on
`6b2aa2fb291ac47f486240e76bf2cf6378d6e8af`.
Only the four parent-authorized source/test/helper/report paths are copied
into main after hardening. No local GPU/server activity, timing workload,
commits or pushes. Correctness runs were explicitly parent-authorized.

## Motivation, not a candidate speed claim

Parent-reported baseline CPU screen, actual shared header / synthetic V=131072:
greedy 0.0167–0.0405 ms; top_p=0.9 peaked 0.4534 ms, broad 2.0385 ms,
flat 3.3259 ms; top_p=1 peaked 12.3397 ms, broad 12.0871 ms, flat 2.914 ms.
These figures were supplied by the parent, not measured in this follow-up;
the parent owns publication of `sampling-cpu-screen.json`.
They motivate addressing full probability sorting before a device rewrite.
They do not establish an actual agent-turn fraction or a candidate gain.

The parent subsequently measured the independent-oracle probe
`7754b61f0f67d1cd30db1be054ed620236e4fba2ece9d333eb762a0d32e39a20`,
same executable option off/on, in `sampling-radix-g2-corrected.json`:

| Synthetic case | Off median ms | On median ms | Reduction |
| --- | ---: | ---: | ---: |
| Peaked top_p=1 | 13.1294 | 1.42045 | 89.18% |
| Broad top_p=1 | 12.45515 | 1.32035 | 89.40% |
| Broad top_p=0.9 | 2.12865 | 0.63035 | 70.39% |

Greedy was unchanged in that parent screen. The first accidental historical-
baseline comparison is preserved as invalid / `passed=false` in
`sampling-radix-g2-screen.json`, not accepted evidence. These are
parent-reported CPU sampler results for the **pre-TLS-hardening** binary,
not actual HTTP/agent gains or new timings of the frozen candidate below.

## Change and correctness argument

Only production-source change: `c/qwen36_sample.h`. The two existing sort
sites now call `sample_prob_sort`; `sample_prob_sort_qsort` explicitly retains
the original comparator/qsort reference.

`DORY_CPU_SAMPLE_RADIX=1` enables the candidate, cached on first sorting use
**per thread**.
Unset, `0`, or any other value retains qsort. Set the option before process
startup; live environment changes are unsupported, including between threads'
first uses. Thread-local constant initialization removes the new shared
first-use data race without changing sorter arithmetic.
The option affects users of this shared header, including Qwen and Dory;
it does not implement a new Inkling sampler.

For nonnegative finite IEEE binary32 floats, unsigned probability bits are
monotonic in numerical value. Four stable 8-bit LSD counting/scatter passes
sort complemented bit keys ascending, hence probabilities descending.
The two existing rank builders append entries in strictly ascending token-ID
order. Stability therefore preserves ascending IDs for equal probabilities,
exactly matching the original comparator.

The helper **checks** strictly ascending IDs; it does not assume arbitrary
rank arrays satisfy that contract. Unordered/duplicate IDs, signbit values
(including -0), NaNs/infinities, incompatible float size/characteristics/
representative encodings, host denormals-are-zero behavior, scratch-size
overflow or scratch allocation refusal all select unchanged qsort.
The representation guard applies to this new sorter, not a claim that the
pre-existing exponent-bucket sampler supports every floating representation.

All original max scans, `expf` inputs and outputs, exponent-bucket selection,
FP64 sequential sum/CDF order, top-p boundary conditions, fallback policy,
and `rand()` expressions remain unchanged. A matching complete sorted rank
implies identical subsequent FP64 addition order, not merely a close mass or
the same top-1. No fixed top-k approximation, different RNG, or distribution
change is introduced.

Scratch is one `SampleProb[n]` temporary: about 1 MiB at 131072 entries on
this build, plus two 256-entry `size_t` histogram/offset arrays (~4 KiB stack).
Four passes return directly into the original rank buffer. Allocation refusal
uses qsort without consuming RNG or failing the request. Scratch is per call;
reuse and a small-array threshold are not added without timing evidence.
Small candidate sets might regress; this remains default-off.

This is an original, general stable LSD sort, not copied device sampling.
For source context, inspected FlashInfer revision
`8b95baaf18fca504ec438732b5f4258d13aadf92`
[topk.cuh](https://github.com/flashinfer-ai/flashinfer/blob/8b95baaf18fca504ec438732b5f4258d13aadf92/include/flashinfer/topk.cuh)
contains radix-based device selection (`RadixRowState`, `RadixSuffixSum`,
ordered representations). That supports radix as established machinery,
not equivalence of FlashInfer's filtering/RNG/tie policy to this sampler.
The G0 report's non-drop-in device-sampling assessment remains unchanged.

## Correctness results

GCC 16.2.0; all builds use
`-O3 -std=c11 -ffp-contract=off -Wall -Wextra -Werror -static ... -lm`.
All three candidate executables compile without diagnostics.

* New `c/tools/dory_agent_path_radix_test.c`: **609 checks, zero failures** in
  each of three separate processes: option unset, `1`, and `other`.
  Eight gated Windows threads exercise simultaneous first use of only the
  new cache; this is not a claim that existing global RNG/diagnostics are
  generally thread-safe.
* Complete rank equality with qsort at lengths 0/1/2/3/7/31/256/1025/131072:
  zeros, all ties, subnormal permutations, broad finite bit patterns,
  cutoff-adjacent values, mixed zeros/subnormals/normals/FLT_MAX with ties.
* Explicit qsort-dispatch checks for signbit, nonfinite, unordered/duplicate
  IDs, injected temporary-allocation refusal, and host DAZ mode. DAZ state is
  restored within the test process.
* Same-seed sampled tokens, RNG draw count and next RNG value at V=1/7/131072,
  flat/peaked/broad/near-tied logits, temperature 0/0.7, top_p=0.5/0.9/1.
  Also checks that changing the environment after startup selection does not
  change the cached option.
* Unmodified `c/tests/test_qwen36_sample.c`, rebuilt against this header:
  **1612/1612 draws match the independent full-sort oracle**, with the
  existing greedy/NaN/infinity/tie checks passing, both option unset and `1`.
* `git diff --check` passes (Git only reports its existing LF/CRLF conversion
  warning). No numerical thresholds, oracle source, or production RNG changed.

The only production-source change from the measured G2 candidate is the
startup-cache declaration/comment: C11 `_Thread_local`, C++ `thread_local`,
or MSVC C `__declspec(thread)`. Reversing just that block reproduces its prior
header SHA-256 `d4c806454247bdfca2a1384d1cd1eb236b4ffb02cc5ff6ff0747021486e5efeb`.
An isolated GCC assembly comparison of the flag accessor shows the expected
shared-static addressing replaced by `__emutls_get_address`/TLS metadata,
plus register/stack bookkeeping; the option comparison remains the same.
No sort/probability/CDF expressions changed. This is a source-locality and
accessor-codegen check, not a claim of bit-identical whole-function assembly.

MinGW implements this TLS using its standard emulation runtime. Initial
dynamic-runtime probe launches failed in the loader before tests ran;
`-static-libgcc` alone still required `libwinpthread-1.dll`. Final probe builds
use `-static`; PE import inspection confirms only Windows/UCRT DLLs, no
compiler/pthread DLL deployment. Parent server builds must similarly link the
standard runtime or supply their existing toolchain runtime path. No new
production API, library download or installed artifact is introduced.

## Queue ready; timing not executed

Worktree:
`C:\Users\giaco\.local\share\opencode\worktree\572e73\dory-sampling-reference`.
Candidate probe `c/tools/dory_agent_path_radix_sampling.exe` is built from the
existing `c/tools/dory_agent_path_sampling.c` against the modified header.
Original baseline probe `c/tools/dory_agent_path_sampling.exe` is unchanged.
The original probe used `serve_sample_sorted` from the header: after changing
both sorting sites, that comparison alone is **not independent** and is not
accepted as a candidate correctness oracle.

The rebuilt probe (schema 2) now owns `oracle_desc`, `oracle_prepare` and
`oracle_draw`: original sequential equations with an explicit libc qsort and
its own comparator, never `serve_sample_sorted`, `sample_prob_sort` or the
header comparator/argmax. It constructs each full-sort reference once outside
timing. This matches the independence pattern of the unchanged
`c/tests/test_qwen36_sample.c`, whose `ref_sort` owns its qsort and already
passed all 1612 draws with candidate `1`.

New `--check 4` mode was executed with option unset and `1`: nine cases /
36 draws / 24 RNG calls in each process, independent-oracle and RNG checks
pass; all off/on token checksums match. This mode calls no timing clock,
performs no warmup, and emits no timing measurements. It does not constitute
a candidate performance run.

When the parent authorizes a CPU measurement slot, primarily alternate
**this same rebuilt executable** candidate-off/candidate-on, with identical
repetition caps and vector generation. The old unchanged baseline executable
is an optional historical control, not the sole comparator: reference
preparation/allocation changed between helper revisions. Record option/variant
and binary identity externally; the probe JSON does not label the sort option.
Adaptive call counts may differ; checksums are comparable only for identical
case/count/seed sequences. Inspect per-case distributions; do not infer token
identity from checksums across differing sample counts.

No frozen TLS-hardened candidate timings have run in this workstream.
The parent's earlier CPU speedups above are not actual serving/agent gains.
Parent-owned supported temperature/top-p, SSE, tools and API measurements
remain required before promotion; the production default remains off.

## SHA-256 identities

| Artifact | SHA-256 |
| --- | --- |
| Modified `c/qwen36_sample.h` | `f9dec36d004882e8351c652309fa56711da01834908a8576d37ee586e59cf86d` |
| Updated `c/tools/dory_agent_path_sampling.c` | `b292b3a207bf27dbf63a5523e99f2d576f6523d79f6a07b2785a7f15fba5f808` |
| `c/tools/dory_agent_path_radix_test.c` | `e0adb60e1acc10c1dd719b5453b4af0b0bc6bdc9d1ea506d4ca59486e0546418` |
| `c/tools/dory_agent_path_radix_test.exe` | `601f35fc6e544376244648bd20b8c0dce91f333da6d93c4e47633ee89a6d8d9e` |
| `c/tools/dory_agent_path_radix_oracle.exe` | `74679756614398178703a554206b93ea15b75ce3b2d19db64f8b7ba2fddf231e` |
| `c/tools/dory_agent_path_radix_sampling.exe` | `282578070ba727da03bf019a4412eae5f97d32cb52d83b03587b04b2046a1615` |
| Original `c/tools/dory_agent_path_sampling.exe` | `4206866c76b96582835eab322a21ba1f482fd66bf7c10092fad217f258d38c12` |

Compiler:
`C:\Users\giaco\AppData\Local\Temp\opencode\dory-tools\winlibs\mingw64\bin\gcc.exe`.
Private binaries remain worktree-only, not published source artifacts.
