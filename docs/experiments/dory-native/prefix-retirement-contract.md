# EXP-PREFIX-RETIREMENT-CONTRACT-001 — bounded CPU specification

Baseline: `f7f45b2522d97bb5a30f568e3191d21d220f87d3`.
Requirements R1 preservation, R2 lifecycle eligibility, R3 bounded adverse
cases, R4 completion/ownership evidence, R6 deferred recipients, R9 incomplete.
Evidence E136/E137/E138; M16.

**CPU specification/model passes. Current backend release-acknowledgement
gate remains unsatisfied. No native reclamation candidate, actual CUDA
retirement, GPU/timing run or production change. NO_CHANGE retained.**

## Contract before implementation

`prefix-retirement-contract.json`, SHA
`5d4374cca9c5077c0b54765033b0663935123be07a4f9702e26ab4a2ff9f33da`,
declares the scope before the CPU model:

- Target **already-invalid ring-shadow reservations only**. Retain host
  tokens/hidden/logits and device hidden buffer. Never evict or resize a valid
  checkpoint, even after a short save, or claim its loss as a memory gain.
- Require prefix/resident/window geometry, owned nonzero ring reservations,
  invalid checkpoint and decision-relevant invalid-lifecycle-window evidence.
  The actual traffic/window evidence is unknown; default decision is HOLD.
- Invalidation is **not completion**. Pending compute readers or copy
  writers/restores prohibit release. Cover both stream domains with successful
  completion evidence; an absent stream would need explicit absence evidence,
  not a guessed success. Admit no new users while retiring.
- Require a model-instance/owner/generation-bound quiescence proof. Invalidation,
  save/growth or new users/completions invalidate prior proofs. Another owner,
  copied token or stale generation cannot authorize release.
- Deduplicate recurrent aliases. Free only owned K/V ring buffers, never base
  KV/weights or another state's data. Require checked per-buffer release
  acknowledgement before clearing ownership/accounting.
- Failed/unknown completion or release latches quarantine. No automatic reset,
  retry, fallback or double-free. Partial confirmed releases cannot be rolled
  back; unconfirmed ownership stays retained/unknown, not advertised as freed.

These are requirements for a possible future path, not a change to current
prefix cache policy. The contract and model have `execution_enabled=false`.

## CPU model and adverse counterexample

`c/tools/dory_prefix_retirement_contract.py::RingContract` is a small byte/
lease specification, not the production state ABI, actual prefix API or a
CUDA emulator. Bounds:8unique slots,64rows,4bytes/row,16pending leases,
256events/scenario,16grow/shorten rounds. Maximum active fixture payload is
4096bytes, not the prior source-derived hundreds-of-MiB reservation.
Synthetic metadata and payload equality check model preservation only;
actual prefix replay, numerical parity and GPU error paths are not qualified.

Independent compute/copy leases retain owned buffer identities through
invalidation. A successful synthetic fence is insufficient while either
lease remains. New work after a fence makes that proof stale. The model's
retirement admission is synchronous/exclusive; tests do not prove real
concurrent lock or stream/event behavior.

The deliberate unsafe counterexample clears ring descriptors immediately
after invalidation while a copy user is pending. Completion detects the
missing buffer and quarantines the state. It shows why a validity bit alone
cannot establish safe reclamation; it is **not an observed production UAF**.

The stronger mock backend explicitly acknowledges release. This lets tests
exercise the desired contract; it is not supplied by the current backend,
and setting `checked_release=True` in a Python fixture does not grant native
authority. Real path selection remains absent.

## Source interface gap — hard gate, not a compensated score

Source-bound inspection reuses unchanged:

- `dory_prefix_invalidate`: sets valid0, not a stream join.
- `dory_prefix_save/prepare`: submit snapshot/restore work asynchronously;
  valid or clean metadata does not itself prove completion.
- `cuda_chain.cu::cc_finish`: checked compute synchronization and checked
  active copy-stream synchronization exist. A proof must still exclude new
  admissions after completion.
- `cuda_chain.cu::cc_free`: **void**; synchronization results and cudaFree
  return are not surfaced as checked per-buffer acknowledgements; device/
  lost-state branches conditionally skip work. Its final cudaGetLastError
  result is discarded.
- `dory_prefix_free`: currently ignores the returned cc_finish result before
  teardown. That is not a checked adaptive-retirement transaction.

Therefore current `cc_free` cannot simply be wrapped in a success flag to
satisfy this contract. A host descriptor disappearing or a local requested-
byte counter decreasing does not prove successful device retirement/free.
This is an interface/evidence gap for a **new adaptive policy**, not proof
that the installed destructor currently produces wrong outputs.
No backend rewrite or bug-fix claim is made.

## CPU verification

From `c/`:

```
python -m pytest tests/test_dory_prefix_retirement_contract.py tests/test_dory_prefix_retention_g0.py tests/test_dory_lifecycle_g0.py -q
21 passed, 43 subtests passed in 0.42s
```

Covered:

- Full valid-checkpoint bytes/metadata/reservations unchanged under attempts
  after growth and short re-save, including pending restore/copy users.
- Alias deduplication, both streams pending, one stream still pending,
  new users after a fence, foreign/copied/stale proofs and closed admissions.
- Failed/unknown compute/copy completion and pending-user completion errors
  quarantine; subsequent save/fence/invalidate/retire cannot revive the state.
- Failure/unknown result at each of4fixture buffer positions (8scenarios):
  only earlier acknowledged releases are counted, unconfirmed objects retained,
  host metadata unchanged, no rollback or retry.
- 16long->short->preserve-valid->invalidate->checked-mock-release rounds.
  Exactly1024fixture bytes released per successful round, not actual VRAM.
- Unknown eligibility, unchecked backend, prefix disabled/nonresident,
  capacity<=window, missing ownership, nonboolean evidence, invalid geometry
  and all declared bounds. No native release branch is present.

Deterministic scenario receipt:

```
valid_short_after_long_preserved true
two_streams_and_checked_mock_ack_required true
failed_or_unknown_completion_quarantined 4
partial_release_failure_or_unknown_positions 8
grow_short_preserve_invalidate_mock_release_rounds 16
actual_backend_retirement_qualified false
G1_selected false
```

Inherited retention tests replay the prior48stage native descriptor receipt,
not a new native/CUDA run. There were no failed test runs or performance
trials in this increment. Prior G0 receipt, both failed CPU timing receipts
and the consumed diagnostic claim remain byte-identical. No model weights,
installed process, clocks/power/driver/display or cache defaults changed.

## Decision, ranking and next step

Contract-model prediction holds: invalidation alone is ineligible; valid
checkpoints are preserved; checked, quiescent invalid-owner cleanup can be
specified without pretending partial errors are rollback.
But actual traffic eligibility and a checked backend release/retirement path
are **not established**, so native G1 is not selected.

NO_CHANGE remains the deployment incumbent. M16 is conditional research,
not a ready memory optimization. Before spending backend implementation
effort, map accessible lifecycle evidence to the eligibility contract:
whether invalid high-water reservations persist for a useful interval versus
brief miss->prefill->save, or whether the large retained checkpoint stays
valid (and is intentionally preserved). No idle-time or hit-rate assumption.
If that evidence is unavailable or negligible, defer this route.

Only a separately justified checked-retirement design could then seek G1;
it must address device/context loss, completion acknowledgement, publication/
admission ordering, aliasing, failed allocation/release and grow/shrink cost.
No automatic candidate patch, GPU run or timing campaign is queued.
Both CPU noise failures remain closed negative; no retries/threshold changes.

Transfer proof obligations/unit/failure cases, not device-free guarantees,
memory totals or recipient gains. Map recipient stream/lease/checkpoint/
allocator semantics first; recipient campaigns remain deferred.
Qualified performance, G2–G5, actual latency/VRAM improvement, matched
ceilings, convergence and measured transfer savings remain unestablished.
