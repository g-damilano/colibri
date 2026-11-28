# Opt-in single-checkpoint prefix reuse

Set `DORY_PREFIX_REUSE=1` on the development engine process; default is `0`.
The setting is validated as an integer in `0..1`. No installed runtime,
registration, original GGUF, or authentication change is required.

One state owns one full prompt checkpoint. An identical prompt or extension of
the entire checkpoint may hit. A shorter/divergent prompt is a miss/reset;
there is no trie, partial-prefix rewind, cross-state cache, or generated-token
checkpoint. Ordinary context continuation still uses the existing state API.
This is not a tenant-isolated shared cache; do not opt a shared deployment into
cross-request caching without considering its cache timing policy.

## Correctness and memory contract

- Loaded weights are immutable during a state's lifetime. Compatibility checks
  explicit metadata, float bits, model/weight/state identity and execution
  geometry. Reset, trace mode, mismatch or inference failure invalidates.
- Save requires completed current-position logits, not stale/headless logits.
- Global and CPU history KV are retained in place. Resident sliding rings that
  can wrap are snapshotted once per unique slot; `last_loop` aliases are not
  duplicated. All snapshot/restore work uses the existing chain stream.
- The reported `snapshot_bytes` counts ring bytes copied per save/restore,
  not total reserved memory. `device_bytes` includes reserved ring buffers and
  hidden state. Ring bytes are the sum over unique overwritable slots of
  `min(prompt_length, slot_capacity) * kv_heads * head_dimension * 8`.
  Geometric allocation can reserve more than live rows, bounded by full rings.
  Host tokens, hidden/logits, key and bookkeeping consume additional memory.
- Cancellation while extending a committed checkpoint may retain it. Live
  state can be dirty; restoring rings/hidden before subsequent work is ordered
  asynchronously. A first cached DATA frame can precede restore completion,
  so TTFT must be paired with total and after-first-DATA times.
- Failed CUDA execution is not a CPU fallback. Prefix reuse does not change
  depth, precision, attention semantics, quantization or context limits.

The original-checkpoint 1,025-token/window-1,024 test copies 576 MiB in
`per_loop`, 216 MiB in `last_loop`. This feature trades bounded checkpoint
memory/copies for saved prefill computation; it does not solve low-VRAM
scheduling.

## Reproduction

Use a private scratch directory and the same development executable/backend.
GPU runs require `GQ_EXACT=1`, `DORY_CUDA_RESIDENT=1`; qualified batch capacity
is `DORY_PREFILL_BATCH=8`. Serialize GPU workloads, disable device timing, and
unset `DORY_ACTIVITY_DLL` / `DORY_ACTIVITY_OUT` for latency measurements.
The qualified backend now specializes multi-row exact Q5_K/Q6_K decoding by
default; `COLI_CUDA_BD_FLOAT_STATIC=0` selects the generic matrix reference.
This does not enable prefix reuse or resident execution by itself.

From the repository root, substitute existing paths:

```text
python c/tools/dory_prefix_accept.py --engine ENGINE --model LINK_SNAPSHOT_DIR --scratch NEW_PRIVATE_DIR --out RESULT.json --cache per_loop --groups 3 --repeats 3
python c/tools/dory_prefix_accept.py --engine ENGINE --model LINK_SNAPSHOT_DIR --scratch ANOTHER_NEW_PRIVATE_DIR --out CANCEL.json --cache last_loop --groups 1 --repeats 1 --prefill-cancel
python c/tools/dory_serve_accept.py --engine ENGINE --model LINK_SNAPSHOT_DIR --out SERVE.json --cuda --resident --batch 8 --loops 4 --prefix-reuse --cache last_loop
python c/tools/dory_api_accept.py --engine ENGINE --model LINK_SNAPSHOT_DIR --out API.json --cuda --resident --batch 8 --loops 4 --prefix-reuse --cache per_loop --qualify-tools
```

Repeat both cache modes. The benchmark alternates fresh feature-off/on process
groups; it is **real engine protocol**, not HTTP/network or general agent
latency. Diagnostic hits are checked, not inferred from speed. The optional
prefill-cancel test requires cancellation after ACCEPT and before any DATA on a
long extension, then a diagnostic hit/exact recovery of the committed prompt.

Build `tests/dory_prefix_harness` with the normal strict Dory flags; pass a GGUF
fixture, optionally `--cuda`, and optionally `--long-window` after `--cuda`.
The long-window flag uses the loaded model's window and tests depth four in
both cache modes; short tests cover depths one through four. Do not count a
CUDA-compiled invocation without `--cuda` as GPU evidence.

For Python regressions on Windows, run from `c`, set child-inherited
`PYTHONUTF8=1`, and set `CC` to the existing native compiler. `-X utf8` alone
does not set the encoding of spawned Python processes.

## Counter collection

`dory_ncu_run.py` accepts an explicit kernel filter/skip/count and uses strict
application replay, no cache flushing or clock locking, dynamic pipeline
boost, and no CUPTI activity subscriber. `--number-format eu` parses a host
locale with decimal commas; default `en` expects decimal points.
`--summarize-existing` re-parses completed private captures without GPU work.
`--default-format` leaves the format selector unset, verifying actual backend
defaults; `--static-format` explicitly enables specialization. With neither
flag the collector explicitly selects the generic reference.

For the validated checkpoint/depth-four experiment only, serial `<1>` kernels
skip 769 warmup matrices and collect eight; prefill `<4>` kernels skip zero
because the warmup uses `<1>`. The demangled Nsight filter is
`regex:bd_gemv_f_k<\(int\)1>` or `regex:bd_gemv_f_k<\(int\)4>`.
Derive new launch selections for other configurations; these are not engine
constants or a whole-model traffic measurement.

See `STATUS.md`, `PERFORMANCE.md` and their structured evidence for actual
results, transient failures and still-unqualified production objectives.
