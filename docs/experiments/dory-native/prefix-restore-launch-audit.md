# EXP-PREFIX-RESTORE-LAUNCH-AUDIT-001 — exact image; PDL0-only plan

Baseline `e6775d3d95b0cf43098766c5df62ca4c78123430`; E145/E146/M18.
Requirements R1/R3/R4/R6/R9. NO_CHANGE remains installed.

**Offline code resolves the retained image's dependency instructions. The
disabled correctness-only G1 plan explicitly selects ordinary-stream PDL0
for both paths. PDL1 is not admitted. No native implementation/G1 execution,
backend load, compilation, CUDA call, serving request or timing occurred.**

## Exact artifact and launch scope

- Private `dory-serial-packed-v1/coli_cuda.dll` SHA
  `1233173adb8c987526e8358b19b8b29b30f29c50bd54548b86ddabc40252f33c`
  matches the published installed deployment and prior compiler audit.
  This is **artifact identity**, not inspection of an active loaded module.
- Retained full-image PTX SHA
  `0431690516c8fe427e04c2a34f74a096820f5c4913189b5acbc18dbcebc53b25`.
- New seven-function SM120 SASS extraction SHA
  `bc95748109bca24905e4739985e684c931a7e55655e3c2105912feadd38a890b`.
  Every function has one matched PTX/SASS definition and complete contiguous
  instruction encodings. Raw disassembly remains private.
- Qualified cuobjdump/nvdisasm13.2.86 hashes are checked against the prior
  tool manifest. Neither tool loads the inspected DLL as a backend.
- Current `backend_gpu_compat.h`, `cuda_chain.cu`, `dory_cuda_attention.cuh`
  and `dory_prefix.h` are LF-byte-equal to native source revision `1af3c5d5`.
  This is stronger than assigning current source semantics to an unrelated image,
  but still not a dynamic dispatch or runtime-mode observation.

| Kernel | PTX waits | SASS waits | Static instruction slots |
|---|---:|---:|---:|
|dory_scores_kernel|0|0|848|
|dory_attention_fused_kernel|0|0|2208|
|dory_softmax_kernel|0|0|784|
|dory_values_kernel|0|0|568|
|cc_copy_k|1|1|416|
|cc_regions_k|1|1|40|
|cc_copy_grid_k|1|1|216|

In this SM120 image, each copy's PTX `griddepcontrol.wait` corresponds to
SASS `ACQBULK`. The parser checks this paired representation, not a generic
cross-ISA theorem. The complete retained PTX contains zero explicit
`griddepcontrol.launch_dependents` instructions. Instruction counts are
static identity evidence, not operation times or performance estimates.

Source launch behavior:

1. `COLI_CUDA_PDL=0` makes `coli_pdl_on` return false before the device/PTX
   capability probe; `coli_launch` takes the ordinary `<<<...,stream>>>` route.
2. Otherwise extended programmatic serialization is conditional on nonlegacy
   stream, device capability and the TU's PTX probe. A capable device name
   alone does not establish the active host launch mode.
3. Missing explicit predecessor trigger does **not** prove ordinary dependency
   visibility. NVIDIA CUDA13.2 Programming Guide §4.5.2 explicitly states that
   even with an implicit trigger after primary blocks exit, secondary blocks
   may start before the primary's data is visible; secondary PDL kernels must
   use dependency synchronization **or another proven visibility mechanism**.

Authority:
https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
(v13.2, page dated2026-03-04; consulted during this increment).

The four Dory attention kernels' absent waits leave the required PDL-enabled
visibility proof unsatisfied in this audit. This is a concrete static
correctness concern, **not an observed runtime corruption or blanket
invalidity finding against historical tests**. Current installed effective PDL
is UNKNOWN: no active process was inspected or restarted. Do not silently
extend prior CPU FIFO witnesses to PDL1 or modify the installation to test it.

## Disabled, bounded native correctness-only plan

`prefix-selective-restore-g1-plan.json` is E146. Execution and G1 selection
are false. It is a prepared plan, not a candidate patch or test receipt.

- Fresh owned workers pin `COLI_CUDA_PDL=0` **before** static selector
  initialization. Record actual loaded binaries, effective environment and host
  launch-route evidence; reject unexpected PDL launches. Both unchanged full
  restore and any later selective candidate use the same ordinary-stream mode.
- Four worker groups, one per fixed copy-kernel/fused-attention combination;
  never change those cached selectors inside a worker. Each covers per_loop
  batch1/8 and last_loop serial:12blocks,6lifecycle cases each, at most72
  synthetic cases. Fault case subtests have at most8injection positions.
- Synthetic native buffers have real head pitches and distinct seeded K/V
  words; small rings permit first/full/multiple turns without changing actual
  model semantics. Seeded logits equality is labeled synthetic, not inference.
- Eight separate actual-model case identities cover both cache modes,
  short/exact replay, near-ring boundary, extension resave/resize and
  headless/cancel recovery. Context2048 and original weights/config/window
  remain unchanged within each pair. At most16384**total** token-rows across
  reference+candidate, including prefill/recovery/failed partial work.
  Cases may run inside the already-matching worker group; do not exceed
  four process starts or600seconds. If the budget cannot cover the planned
  cases, stop incomplete rather than expand/retry.
- The future harness must seed/guard **all allocated but otherwise undefined
  K/V, hidden and shadow-tail bytes** identically before fixtures use them,
  including newly grown allocations. Otherwise full-buffer parity would
  compare undefined storage. This is explicit diagnostic initialization,
  not an actual-default performance claim.
- Compare complete live/saved K/V, hidden and logits, plus all checkpoint
  metadata. Bitwise complete-buffer parity is mandatory for this copy-only
  change; supplementary numerical gates remain abs≤0.001,RMSE≤0.0001,
  cosine≥0.99999999 and exact top1. Zero-norm cosine is undefined, not a pass.
- Do not insert waits between operations intended to exercise pending
  save/write/restore/resave ordering. Compare after specified completion
  boundaries. A diagnostic fence at every operation would mask the uncertainty.
- Error seams may inject failed API/completion statuses, never illegal GPU
  memory accesses, device resets or driver faults on the shared desktop.
  Explicitly label simulated faults; they cannot qualify real lost-device
  cleanup. Expected injected failures require refusal/quarantine and owned
  cleanup proof, not reading failed-device buffers as successful parity.
- Qualification of instrumentation, injection seams, cleanup, memory/device
  admission and exact artifact pairing is required **before** any worker.
  These gates are currently unresolved; no execution is selected.

Coverage includes zero/one/two spans, batch1/8, both alias modes, pending and
clean repeated restores, extension resave, resize with pending shadow readers,
cancel before/after DATA, preflight rejection, partial enqueue/submit and late
failure. No payload, context, precision, API or valid-checkpoint eviction change.

Independent valid reference **timing** controls remain mandatory before any
later performance measurement. The correctness oracle is the unchanged full
restore. Prior failed timing designs, consumed claims and recipient deferrals
remain unchanged.

## Preserved offline failures and verification

1. Offline attempt v1 failed because sanitized PATH omitted `nvdisasm`.
   Its stdout records cuobjdump's fatal missing-tool message; failed receipt:
   `Temp/opencode/dory-prefix-restore-launch-audit-v1/audit.private.json`,
   SHA `a68728be1ad872e7ab092692240622d2777910fd463a99248c040ddb7f3a0168`.
2. v2's tool job succeeded after adding the hash-checked nvdisasm directory.
   Analysis then rejected an incorrect parser assumption that SM120 would
   spell its wait `GRIDDEPCONTROL.WAIT` rather than `ACQBULK`. Failed receipt:
   `.../dory-prefix-restore-launch-audit-v2/audit.private.json`,
   SHA `2fdac6a48bf9eefa685c3f56b30da80d36f119f82d1f5031c2fa63ab7f583e7c`.
3. Parser correction has a positive paired-PTX/SASS test and a mismatched
   negative test. v3 **reuses the hash-pinned successful v2 disassembly**;
   no third disassembler worker ran. No measurement gate was relaxed.

Final private receipt:
`Temp/opencode/dory-prefix-restore-launch-audit-v3/audit.private.json`,
SHA `70d14b605ab8e96a7645d344ac036c88ed218fba54f0451ad8a6df91d4b75b1b`.
Fifteen bindings include scripts/tests/plan/public identity receipts, native
sources, two offline tools, exact DLL/PTX and retained SASS.

```
python -m pytest tests/test_dory_prefix_restore_launch_audit.py -q
5 passed, 7 subtests passed in 0.15s
```

Combined prior contract/model regression:
**58 passed,90subtests passed in1.13s** (new audit plus the eight suites
recorded in E144). Tests reject accidental enablement/timing/PDL1, loosened
numerics or budgets, missing lifecycle coverage, incomplete/ambiguous
symbols, missing disassembly and PTX/SASS wait mismatches.

## Decision and handoff

Exact retained-image findings and an explicit **PDL0-only** prospective variant
are established. Installed effective mode and native correctness remain
unobserved. Keep PDL1 out of M18 admission; no installed setting is changed.
Next work is qualification of the sealed harness/admission/error seams and
pairing before native G1 selection, not another generic interval test.

No new qualified gain, G2–G5 completion, real-workload latency/VRAM improvement,
matched ceiling, convergence or measured transfer saving. Transfer only the
launch-visibility exclusion and prepared correctness design; recipient
campaigns remain deferred. NO_CHANGE retained.
