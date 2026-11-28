# EXP-PHYSICAL-PROVIDER-FEASIBILITY-001 — CPU source audit

## Decision

**No physical provider is qualified. GPU HOLD remains.** An owned
DxgKrnl/ETW collector is a plausible research candidate, not a solution proven
by installing GPUView or receiving zero loss counts. Exact device mapping is
still **unknown**. Do not activate native workers or weaken the monitor.

This increment inspected11 local header/script files, primary documentation,
and installed publisher metadata. `wevtutil gp Microsoft-Windows-DxgKrnl
/ge:true /gm:false /f:xml` is a **metadata getter**, not trace/event collection:
bounded2s, exit0,714 event definitions,26 selected task entries. No GPU
inventory/API call, trace start/stop, elevation, driver/config change or
inference occurred. Metadata is not a current-idle/ownership observation.

Evidence:
- `provider-feasibility-cpu.json`: versioned installed task/event inventory;
- `provider-feasibility-sources.json`: exact local hashes/anchors, metadata
  receipt and primary URLs/snapshot IDs;
- `provider-feasibility-tests.json`: **4 tests/2 subtests pass**, actual input/
  source hashes verified;
- parser:`c/tools/dory_provider_feasibility_audit.py`, incapable of granting
  admission even when input claims complete coverage or exposes templates.

## Minimum-discriminator findings

### ETW is promising, but event availability is not interval completeness

The installed provider is
`Microsoft-Windows-DxgKrnl/{802ec45a-1e99-4b83-9920-87c98277ba9d}`.
The metadata contains Adapter, Device, Context, DmaPacket, QueuePacket,
HwQueue, SchedulingLog and SchedulingLogContextStateChange tasks. Versions
are indexed from the installed metadata, not copied from a different OS.
The getter exposes **no payload templates**. Event IDs/opcodes alone do not
establish fields, scheduler semantics, PID ownership or rundown completion.

The installed Windows Performance Toolkit GPUView `log.cmd` supplies
conditional source priors: DxgKrnl masks, capturestate, a separate
SchedulingLog state keyword0x04000000, and multiple logger streams. It also
uses fixed names such as CaptureState/SchedulingLog/NoCaptureState and
unqualified `Xperf.exe -stop` paths. **Reject adopting/executing that wrapper
as our controller**: it can collide with or stop tracing we do not own.
No script, xperf logger, registry recommendation or cleanup command was run.

[GPUView documentation](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/using-gpuview)
describes recorded GPU/command-buffer/resource events, administrative capture
and potentially large traces. It does not certify this campaign's required
startup closure, all-engine/context scope or live watermark.

Required qualification dimensions:

1. **Startup:** enumerate existing processes/contexts/queues/adapters and prove
   a completed rundown boundary. A quiet stream cannot establish an empty
   preexisting state. Resolve PID reuse and parent/root identity explicitly.
2. **Scope:** account for CUDA, graphics, copy, video and hardware queues,
   linked adapters and any applicable HAGS/driver behavior. Current HAGS state
   was not queried. Unknown events, queues/engines or payload versions fail.
3. **Loss:** observe event loss, file-buffer loss, real-time-buffer loss,
   consumer decode/queue overflow and circular overwrite; any loss invalidates.
   `EVENT_TRACE_PROPERTIES.EventsLost/LogBuffersLost/RealTimeBuffersLost`
   are documented counters, not a proof that every relevant producer was
   enabled or instrumented.
4. **Ordering/fence:** establish producer coverage through the final cleanup
   cutoff, not merely consumer callback arrival, largest event timestamp or
   controller heartbeat. A consumer-generated sequence number is not a
   producer completeness guarantee.
5. **Clocks/budget:** use qualified QPC→monitor-monotonic correlation and
   bounded nonblocking source publication. ETW delivery/flush latency must
   satisfy the existing source-age/read/final-fence contract; no such bound
   was proved here. Do not silently enlarge it to make a trace pass.
6. **Preservation:** own only our session handles/names; fail on collisions
   without stopping other sessions. No global kernel-logger stop, registry
   edits, elevated service/driver installation or user-runtime interruption.

[ETW properties](https://learn.microsoft.com/en-us/windows/win32/api/evntrace/ns-evntrace-event_trace_properties)
document loss and buffering. [FlushTrace](https://learn.microsoft.com/en-us/windows/win32/api/evntrace/nf-evntrace-flushtracew)
(superseded by ControlTrace FLUSH) delivers buffered events; its documented
contract is **not** an all-producer quiescence/consumer-drain watermark.
[ProcessTrace](https://learn.microsoft.com/en-us/windows/win32/api/evntrace/nf-evntrace-processtrace)
can deliver same-timestamp events unpredictably across CPUs and can take
seconds to return after stop. Offline ETL analysis can support diagnostics,
but does not automatically satisfy the current bounded live admission gate.

### CUDA device nodes and scheduler engines are different namespaces

Fresh local CUDA13.2 (`CUDA_VERSION/CUDART_VERSION=13020`) and Windows SDK
headers establish these **candidate links**, not an actual hardware mapping:

| Link | Source route / exclusion |
|---|---|
| process CUDA ordinal→UUID | `cudaGetDeviceProperties().uuid` or `cuDeviceGet` + `cuDeviceGetUuid`; current driver spelling aliases `_v2`. UUID is16 raw octets; MIG query can identify a compute instance. |
| CUDA→Windows adapter | `cudaDeviceProp.luid[8]` / `cuDeviceGetLuid`, then exact raw8-byte LUID equality or `IDXGIFactory4::EnumAdapterByLuid`. LUID is not a GUID string; no GUID byte-swapping. Values are undefined for TCC/non-Windows in inspected headers. |
| CUDA node→graphics topology | `luidDeviceNodeMask` is a **mask**, not an enumeration index. Linked-adapter/mask semantics need qualified graphics-topology evidence. |
| adapter→scheduler engine | `D3DKMT_OPENADAPTERFROMLUID`, adapter/physical-topology queries, engine-node metadata. `D3DKMT_NODE_PERFDATA` distinguishes **engine NodeOrdinal** from **PhysicalAdapterIndex**. |
| PCI cross-check | `cudaDeviceGetPCIBusId`/`cuDeviceGetPCIBusId` supply domain:bus:device.function; D3DKMT adapter address has bus/device/function but no domain. DXGI descriptor contains no complete BDF. |
| NVML identity | Version-qualified UUID/MIG-aware handles plus full PCI cross-check. No local NVML header was found in the scoped search; online APIs do not qualify the installed library. |

**Never equate CUDA's mask value or its set-bit index with WDDM engine
NodeOrdinal.** `D3DKMT_NODEMETADATA.NodeOrdinalAndAdapterIndex` explicitly
separates physical-adapter index (high word) from engine ordinal (low word).
Nor may CUDA `pciDeviceID` (PCI slot component) be joined to DXGI `DeviceId`
(product identifier). Name/model strings and enumeration indices are not
exact identity; shared PCI location cannot distinguish MIG instances.

Future query evidence must bind boot/driver/topology generation, exact
worker visibility/order environment, process-local CUDA ordinal, UUID scope,
raw LUID/mask, physical adapter, **all** relevant engine nodes and full PCI
identity. Reject missing/duplicate/ambiguous mappings and topology changes.
Bind the complete device inventory required by the grant; do not narrow the
existing all-device contract to index0 by assumption.

[NVML device queries](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)
document UUID/PCI lookup, MIG handles and unstable enumeration order.
Some identity-handle lookups initialize target/additional GPUs: these are
**not CPU-only metadata operations**, so none were called. CUDA/DXGI/D3DKMT
identity calls were also not invoked. Actual ordinal/UUID/LUID/mask/BDF/
engine records remain null.

## Alternatives and feasibility ranking

| Option | Disposition under current hard gates |
|---|---|
| NO_CHANGE / retain HOLD | Only currently feasible installed choice. No evidence gap hidden. |
| Offline TDH payload-schema and rundown/fence contract research | Next smallest CPU-only discriminator for ETW; do not build a full collector before knowing which critical fields/closure semantics exist. |
| Owned narrow ETW collector | Conditional candidate. Requires payload/state-machine proof, scope validation, clock/loss/fence/budget qualification, explicit tracing authority and owner coordination. Effort/gain unknown; no promised savings. |
| Stock GPUView Log.cmd | Rejected as controller because of unowned session/stop behavior; source priors only. |
| Faster NVML/WDDM polling | Still not interval evidence. Snapshot API lists/averages cannot rule out an inter-sample process; no retry/probe performed. |
| CUPTI instrumentation | Useful worker-activity prior, not a demonstrated all-process/all-engine foreign-attachment provider. Local private toolkit has no CUPTI headers; CUDA13.2 release info and rolling newer docs are not interchangeable. Newer compute-context-switch features would need separate exact-version/scope qualification; do not categorically assume unavailable or sufficient. |
| Dedicated/headless isolated device/platform | Conditional authority/platform alternative, not an action taken. Any migration needs separate authorization, exact mapping and scope-matched qualification. |

The current monitor rejects **every foreign GPU attachment**, not merely
busy compute processes. If a target adapter must retain a foreign desktop
context, that can make strict admission impractical there. This is a
conditional requirement/topology constraint, **not** a finding that this
machine currently has any particular process or display attachment.
Do not whitelist graphical contexts or change scope to bypass it.

## Qualification plan and authority boundary

CPU work can next enumerate TDH manifest payload schemas without starting a
trace, pin event versions and design a decoder/rundown/late-event/loss model.
Stop/defer if complete closure cannot be justified or the source budgets
cannot be met. No estimated NR4 speedup compensates for an unresolved gate.

Only a separately **explicitly authorized qualification-diagnostic window**
could later collect topology/identity/trace data, exercise known preexisting
and transient foreign contexts against an independent reference, provoke
loss/overrun/delay cases, and measure perturbation. That is not an admitted
G1/G2 campaign: using an unqualified provider to test its qualification must
not manufacture “valid” GPU timing or interval receipts.
Administrative permissions or a grant alone are insufficient. Do not request
elevation/run captures until the narrower design and preservation plan pass
review; do not change group membership, driver mode, display routing or
registry settings autonomously.

Actual provider qualification **and** exact device mapping **and** fresh
exclusive owner authorization remain separate conjunctive gates before NR4
bitwise device G1. Native/HTTP timing, ceilings, convergence and measured
recipient search-cost savings remain open. No assurance-round credit.
