# EXP-DXGKRNL-CONTRACT-IDENTITY-001

## Outcome and authorization update

The user explicitly permitted GPU use and clarified that minor gaming may
coexist. **GPU permission is no longer a blocker.** That does not establish an
exclusive interval or make game-overlapped timings qualified.

Used that permission for a bounded, low-impact **identity diagnostic**, not
model inference. No applications were stopped, settings/driver modes changed,
trace sessions started or privileged driver APIs called.
An initial snapshot reported RTX5080, driver621.40,10% GPU utilization and
3472/16303MiB total VRAM used; League of Legends was present. This does not
attribute the utilization/VRAM to that game or prove any interval idle.
The full unrelated application list is not published.

Verified:
- CUDA ordinal0 UUID bytes match NVIDIA UUID
  `GPU-e3bed67b-bc9d-6ec0-37ab-b5378f81681a`;
- full PCI identity matches after domain-zero padding normalization:
  CUDA`0000:C1:00.0` / NVIDIA`00000000:C1:00.0`;
- CUDA raw8-byte LUID`8f78010000000000` resolves to the same DXGI adapter
  through `EnumAdapterByLuid`, with exact returned LUID-byte equality;
- reported graphics-device node mask is1, TCC=false. **This is not WDDM
  scheduler-engine1 or proof of engine coverage.**

The diagnostic requests no CUDA kernels, buffers, streams or reset.
Driver/runtime initialization may have internal effects; no claim of zero
internal allocations or unchanged instantaneous VRAM is made.
No inference or performance comparison was run.

## New authoritative contract: narrower than the required ETW fence

Microsoft's [DXGKDDI_SETSCHEDULINGLOGBUFFER](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmddi/nc-d3dkmddi-dxgkddi_setschedulinglogbuffer)
documentation supplies a real synchronous producer rule: after the callback
returns, the GPU must not write further entries to the **previous** scheduling
log; new writes use the replacement buffer.

This is stronger evidence than a quiet period or a generic ETW flush. It
closes a particular old buffer at the OS/display-miniport boundary, scoped
by [NodeOrdinal/EngineOrdinal](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmddi/ns-d3dkmddi-_dxgkarg_setschedulinglogbuffer).
It is **not** a documented user-mode all-producer ETW/rundown cutoff.

Related authoritative structures:
- [DXGK_SCHEDULING_LOG_BUFFER](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmddi/ns-d3dkmddi-_dxgk_scheduling_log_buffer):
  header plus variable log entries;
- [header](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmddi/ns-d3dkmddi-_dxgk_scheduling_log_header):
  atomic wraparound/index pair, capacity and reserved values;
- [entry](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmddi/ns-d3dkmddi-_dxgk_scheduling_log_entry):
  GPU timestamp, operation and context-state-change data;
- [interrupt notification](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmddi/ns-d3dkmddi-_dxgkargcb_notify_interrupt_data):
  per-node/engine scheduling-log interrupt, not a consumer-drain acknowledgment.

The new buffer starts with index/wraparound zero; the remaining entries are
uninitialized. `NumberOfEntries` is allocation capacity, not automatically
the valid record count. Do not parse unused storage as events.
These docs describe kernel/miniport interfaces; none was invoked or exposed
as an imagined user-mode control. GPU-use permission is not driver-install,
kernel-memory access or trace-controller authorization.

## Evaluation against installed432-v0 and monitor budgets

The retained installed `SchedulingLog432-v0` metadata has:
`hAdapter,NodeOrdinal,EngineOrdinal,CpuTimestamp0,GpuTimestamp0,
CpuTimestamp1,GpuTimestamp1,SchedulingLogSize,SchedulingLogData`.
The final field is binary, length-index7. The docs above give a plausible
inner-buffer prior; they do **not** establish that event432 serializes the
same closed buffer with the same version/layout and complete valid entries.
Do not implement a decoder based solely on matching names.

| Required bridge | Finding |
|---|---|
| Old-buffer GPU writes cease after switch return | **Documented**, specified log/node/engine |
| Installed621.40 driver/mode uses this DDI for event432 | Unknown |
| User-mode can request/observe a correlated switch completion | Not established |
| OS serializes every closed-buffer entry to432, without unreported overwrite/truncation | Not established |
| Common cutoff across all engines/queues and context/device lifetime producers | Not established |
| Complete preexisting-context rundown with correlated completion | Not established |
| ETW delivery and consumer drain through that cutoff | Not established |
| Bounds meeting the current monitor contract | Not established |

Current **default**, not newly measured, limits are read0.5s, age0.9s,
gap0.75s, final-fence wait≤1s/global deadline. “Synchronous” gives no numeric
bound here; it does not prove compatibility with those deadlines or the
event's CPU/GPU clock pairs. No timeout was enlarged and no live collector
was implemented.

Therefore the result is **PARTIAL_AUTHORITATIVE_CONTRACT_FOUND**; complete
physical interval coverage and exact scheduler-engine mapping remain open.
This revises the earlier “no specific producer closure found” uncertainty
without falsely upgrading it to a complete public ETW fence.

## Evidence and checks

- `authorized-device-identity.json`: strict CPU-compiled CUDA/DXGI diagnostic,
  exit0; source/executable/query hashes and observed identity;
- `authorized-device-identity-check.json`: separately captured NVIDIA UUID/BDF
  cross-check and explicit user-permission-versus-exclusivity distinction;
- `device-identity-tests.json`: **5 tests/12 subtests pass**, including
  UUID/PCI mismatch, duplicate identity, unsupported MIG-prefix, undefined
  LUID/TCC and invalid address rejection. Tests do not perform GPU calls;
- `dxgkrnl-contract-audit.json`: primary WDK snapshot identifiers, installed
  schema binding and exact default-budget source hash.

`c/tools/dory_device_identity.cpp` invokes only identity APIs.
`c/tools/dory_device_identity_check.py` is a CPU join, not an admission
provider. It does not equate CUDA/DXGI/NVIDIA indices, product IDs or device
node masks with scheduler engines. Matching is a point/process-local
observation, not a persistent mapping across reboot, topology/driver change
or a different visibility/order environment.

## Decision / next discriminator

Permission for useful GPU work is acknowledged; avoid saying the whole GPU
is prohibited. Qualified private G1/timing admission still lacks the required
physical provider/engine coverage, and the observed game is not an exclusive
idle grant. Keep using permitted, low-impact diagnostics where informative;
do not stop gaming/apps or call overlapping timings verified gains.

No new model/kernel implementation, promotion or numerical/performance claim.
NO_CHANGE remains installed; NR4 candidate remains isolated.
Next decisive source evidence is the **OS bridge** from a per-engine closed
buffer to complete432 publication and a correlated multi-producer rundown/
cutoff that user mode can verify within budget. A new generic collector,
another mock, successful tracing or zero loss counts would not supply that
contract. Defer that engineering unless the bridge can be substantiated;
separately controlled diagnostics/isolation require their own review.
Convergence, native/HTTP latency, hardware ceilings and measured transfer
savings remain incomplete.
