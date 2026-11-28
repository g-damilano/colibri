# EXP-OS-ETW-BRIDGE-001 — bounded source search, bridge unqualified

## Decision

**No complete OS-to-ETW publication/rundown contract was established in the
inspected sources.** The documented synchronous old-buffer closure remains
valid at its particular node/engine boundary. It is not upgraded to a
consumer-visible all-producer cutoff.

Stop this public-source search branch pending materially new evidence.
Do not spend another increment repeating generic ETW searches, implementing
a collector, or copying a production profiler's recovery heuristics.
This is a bounded negative result, not proof that Windows has no such bridge.
GPU-use permission remains acknowledged; no GPU calls, traces, driver controls,
inference or timings were needed for this increment.

## New source findings

### Actual consumer/controller implementations are not a physical fence

Inspected pinned PresentMon revision
`e580ac87f21ce7885df7bce46d5022ad789a2eac`, not just search snippets:

- `PresentData/PresentMonTraceSession.cpp:911–941` enables lifecycle and DMA
  events, then requests Context/Device DC_START through capturestate.
  Lines254–255 pass timeout0 to `EnableTraceEx2`. Successful control return
  is not a wait for all produced records and consumer drain.
- `PresentData/PresentMonTraceConsumer.cpp:1293–1319` explains the initial
  context/device mapping strategy and notes potentially missed Device_Start
  records. This is consumer implementation evidence, not a Microsoft provider
  completeness contract.
- `PresentData/GpuTrace.cpp:8–12,321–325` bounds an unmatched packet queue at
  1024 and retires oldest packets “as if they completed.”
  Lines377–404 discuss inaccurate time/process attribution with missed events;
  lines431–435 discuss out-of-order fence stops on some NVIDIA3000-series
  hardware-scheduling configurations. These are source-scoped counterexamples,
  **not observations of this RTX5080/621.40 machine**.
- None of those three inspected files contains `SchedulingLog`. The checked
  generated DxgKrnl header contains a `HardwareSchedulingLog` keyword but no
  event432 serialization/closure implementation. Keyword presence is not a
  decoder, publication barrier or promise to cover every producer.
- `IsEndRundown` at consumer line3034 belongs to the **NT_Process** branch,
  not DxgKrnl context/queue or scheduling-log completion. It cannot be
  borrowed as a graphics rundown fence.

Inspected UIforETW revision`26f61a73bb07f951dd4cae411464774d0dae6cc8`,
`UIforETW/UIforETWDlg.cpp:1335–1345`: capturestate is usage precedent for
initial GPU data (comment scoped to Windows8). No correlated engine-buffer
closure, complete432 delivery or numeric completion bound is specified there.
Read source only; neither controller was run.

PerfView's complete tree at`ea4e78e0e363a0838c963338619221f3e211ddb5`
has no path containing dxg/graphics/gpu/directx (case-insensitive). An initial
guessed parser URL returned404. This narrows that lead only; it is **not**
a repository-wide content search or proof of no embedded/dynamic parser.
Do not cite that404 or tree observation as evidence of Windows semantics.

## Authoritative applicability constraints

1. [DRIVER_INITIALIZATION_DATA](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/dispmprt/ns-dispmprt-_driver_initialization_data)
   documents `DxgkDdiSetSchedulingLogBuffer` availability from Windows10
   version1803 / WDDM2.4. Snapshot
   `0fc264fa5ac429ec5f2b54af2ac5b646e636d6eb`.
   Interface availability is not proof of invocation by installed621.40.
2. Microsoft's [HAGS architecture article](https://devblogs.microsoft.com/directx/hardware-accelerated-gpu-scheduling/)
   (June30,2020) describes the Windows10 May2020 / WDDM2.7 rollout and
   GPU-side quanta management/context switching. The earlier scheduling-log
   DDI's existence therefore does not establish HAGS enabled. Historical
   opt-in/default-off policy is not today's machine state.
3. Installed SDK`10.0.28000.0/shared/d3dkmdt.h:2130–2144` distinguishes
   `HwSchSupported`, `HwSchEnabled`, `HwSchEnabledByDefault`; lines2167–2181
   distinguish WDDM2.9 support state from enabled state. No capability query
   was made. Actual installed scheduler mode remains unobserved by this audit.
4. [DXGKDDI_CONTROL_ETW_LOGGING](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/dispmprt/nc-dispmprt-dxgkddi_control_etw_logging)
   has Enable/Flags/Level, void return, and “Currently, no flags are defined.”
   Snapshot`44f13b3a792737797f81b359eee282d04bd52e53`.
   It supplies no documented capturestate-to-buffer-switch/rundown
   acknowledgment or numeric publication bound.

## Installed schema and deadline compatibility

Reused, not re-enumerated, event432-v0 metadata:
task260, opcode0, channel17, keyword`0x4000000004000000`,
metadata SHA`6140e899b5811331c2a2ac59d47d9d8d651ddc87f8ef25e6f21beb88bda592e0`.
The nine top-level properties have adapter/node/engine and CPU/GPU timestamp
pairs, a size, and opaque data. None is an explicit request identity,
closed-buffer identity, completion marker or loss counter. Such semantics
could exist inside the opaque data or elsewhere; this inventory cannot
exclude that possibility.

Required conjunction remains unproven:

`capturestate → all-engine close → all valid432 entries published →
concurrent lifecycle reconciled/rundown complete → common cutoff →
ETW delivery/consumer drain with explicit completion`.

Defaults remain read0.5s, max age0.9s, max gap0.75s and final-fence wait
`min(global deadline, now+1s)` in`c/tools/dory_boundary_monitor.py`.
No inspected implementation/contract supplies a bound meeting these limits.
Timeout0 from a profiler is not a solution; larger ETW buffers, a stable
utilization snapshot or zero transport-loss counters cannot supply missing
producer closure. No deadline or admission code changed.

## Objective check and frontier

This increment rejects an invalid shortcut: “reuse PresentMon/GPUView's
capturestate and treat profiler output as a complete ownership monitor.”
Those tools may be appropriate for their profiling purposes; their scoped
consumer heuristics are not a physical exclusion certificate.

Evidence is indexed in`os-etw-bridge-audit.json`: seven pinned consumer/
controller source files, repository-tree hashes, installed SDK/schema/monitor
hashes and concrete source assertions. These are source-receipt checks,
not new live-provider correctness tests. No speedup, assurance round,
convergence or measured transfer-savings credit.

NO_CHANGE stays installed. NR4's private device G1/timing remains deferred.
Reopen this path only with a scope-matched authoritative Windows/driver
contract or implementation establishing the conjunction above, including
mode and deadlines. Access to such evidence is an **external technical
dependency**, not a request for another broad GPU permission.
Do not automatically open a support ticket, install a driver/WDK, reverse
engineer kernel memory or reconfigure the user's display.

An alternative, separately reviewed experiment environment/protocol could
avoid relying on this unproven provider, but is not silently substituted for
the existing hard admission contract. Recipient campaigns remain deferred.
