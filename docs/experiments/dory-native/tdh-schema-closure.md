# EXP-TDH-SCHEMA-CLOSURE-001 — metadata success, closure still unproven

## Result and decision

**714/714 installed DxgKrnl schemas enumerated and parsed; zero failures.**
The complete descriptors exactly match the previous publisher inventory
(ID, version, channel, level, opcode, task and keyword). Retained raw metadata
replays identically through the final parser. **12 CPU tests/8 subtests pass.**

This closes the payload-metadata availability question, **not** physical
interval coverage. No correlated rundown-completion or all-producer final
watermark contract was established. **Defer live ETW collector/admission
implementation until that semantic gap is resolved; GPU HOLD remains.**
Do not interpret this as proof that Windows can never provide such a contract.

No trace/session/control API, event consumer, GPU query, native worker or
inference was invoked. Existing provider/ownership gates and installed
runtime are untouched. The native SDK validation executable uses only
`sizeof/offsetof`; it is CPU-only, not CUDA-linked.

Evidence:
- `tdh-schema-query.json`: bounded metadata query, API/ABI counts and scope;
- `tdh-schema-payloads.json`: all714 schema identities/hashes, full selected26
  schemas, exact cross-check to earlier publisher descriptors;
- `tdh-schema-tests.json`: SDK ABI, parser and failure tests;
- `tdh-schema-sources.json`: local SDK/script hashes and primary contracts.

Private raw buffers and the complete parsed714 schemas:
`Temp/opencode/dory-tdh-schema-v1`. They contain **schema metadata**, not live
payload records, actual PIDs/contexts or current device values.

## Method and boundedness

`c/tools/dory_tdh_schema_audit.py` calls only
`TdhEnumerateManifestProviderEvents` and `TdhGetManifestEventInformation`
for the fixed installed decode GUID
`802ec45a-1e99-4b83-9920-87c98277ba9d`.
No `TdhLoadManifest`, provider enabling, logger start/stop or callback
registration is performed.

Each metadata read uses exactly two calls (size, then data), a4MiB ceiling,
4096-entry/property ceiling and bounded UTF-16 offset/termination checks.
Size changes/errors fail without retry loops. The actual query ran in a
parent-controlled30s watchdog; these allocation limits alone are not an
in-process API timeout or proof of bounded live-provider latency.

The ctypes ABI was compared against the actual Windows SDK by compiling and
executing a standalone CPU helper:
`EVENT_DESCRIPTOR=16`, `EVENT_PROPERTY_INFO=24`, `TRACE_EVENT_INFO=136`,
property-array offset112 and provider-descriptor-array offset8; key header
offsets also match. Full GUID/descriptor and manifest/XML decoding source0
are required before interpreting offsets.

The parser retains property type unions, raw flags/tags, literal versus
parameter-index count/length, struct bounds and custom-schema bounds.
It is a **schema inventory parser, not a validated runtime payload decoder**:
it does not prove graph acyclicity, count-reference type/order semantics,
all flag combinations, map definitions or opaque custom protocols.
Runtime decoding would also need the event's32/64-bit pointer-width rules,
not simply the metadata's length8 for pointer-typed fields.

Independent review identified a partial-failure status ambiguity. Final code
sets `passed=false` and CLI exit1 when any schema read fails. The actual
query had zero failures, so its successful status is unchanged.
The original query collector source is retained/hash-bound privately;
all714 retained buffers were replayed identically after that status-only
hardening, **without repeating the metadata query**.

## What the installed versions actually expose

| Task / installed ID-version | Candidate fields / observation |
|---|---|
| Adapter24/25/26-v0 | `pDxgAdapter`, device-object/capability/topology fields, `VirtualGpuLuid`; opcode1/2/3 |
| Device27/28/29-v2 | `hProcessId`, `pDxgAdapter`, `hDevice`, `DxgProcess`, virtualization-related fields; opcode1/2/3 |
| Context30/31/32-v0 | `hDevice`, `NodeOrdinal`, `EngineAffinity`, `hContext`, `ContextHandle`, `ParentDxgContext`; opcode1/2/3 |
| HwQueue422/423/424-v0 | `hContext`, `hHwQueue`, `ParentDxgHwQueue`; opcode1/2/3 |
| SchedulingLog432-v0 | adapter/node/engine, CPU/GPU timestamp pairs, `SchedulingLogSize`, binary `SchedulingLogData` |
| SchedulingLogContextStateChange452-v0 | `hContext`, `NewContextState`; not a global completion record |
| QueuePacket244-v1 versus v2 | v2 appends `DxgSyncObject`; versions cannot share a blindly fixed layout |
| QueuePacket245-v2 versus v3 | v3 appends `DxgSyncObjectArray`; arrays use the `ObjectCount` property index |

SchedulingLog432's `SchedulingLogData` is TDH binary type14,
`PropertyParamLength` flag2, length-property index7 → `SchedulingLogSize`.
The number7 is **not** a seven-byte log format. Adapter's `ReservedTopology`
likewise uses a parameter count index rather than a literal element count.
Current SDK header search did not find a `SCHEDULING_LOG` /
`SchedulingLogData` declaration; that is not a claim about every WDK/vendor
source. Do not invent an inner record format or loss/watermark semantics.

`FenceValue`, `ProgressFenceValue`, submission/completion IDs and timestamp
pairs are useful correlation candidates. A work/queue fence is not
automatically a provider publication barrier. Payload field names alone
cannot establish those semantics.

These are **possible relationship keys**, not an ownership graph already
validated in real events. `hProcessId` is pointer-typed metadata, not proven
PID/creation-time attribution. Handle reuse, concurrent lifecycle changes,
worker-root association and the adapter/UUID/LUID/engine mapping from
`provider-feasibility.md` remain separate unresolved requirements.
`VirtualGpuLuid` must not silently become a physical CUDA/DXGI LUID join.

## Rundown and final-watermark audit

No descriptor in the **enumerated714-entry installed manifest** uses opcode4
(`DC_END`); selected object families have opcode3 (`DC_START`) records.
This is a scoped schema observation, not proof that runtime completion can
never be signaled through another mechanism/provider.

The reviewed generic contracts do not fill the gap:

1. `evntrace.h` calls opcodes3/4 collection start/end markers. This does not
   specify a globally atomic inventory, all-producer membership or a
   request-correlated end-of-rundown acknowledgment.
2. [EnableCallback](https://learn.microsoft.com/en-us/windows/win32/api/evntprov/nc-evntprov-penablecallback)
   says a provider may take whatever action seems appropriate on capture
   state, typically writing state events. Support, membership and completion
   must come from the specific provider contract.
3. [EnableTraceEx2](https://learn.microsoft.com/en-us/windows/win32/api/evntrace/nf-evntrace-enabletraceex2)
   with nonzero timeout waits for provider configuration/callbacks, not
   necessarily asynchronous state production or delivery/decoder drain.
4. GPUView's separate capturestate/stop/merge steps are usage precedent, not
   a common correlated barrier across streams. Its unowned session controls
   remain rejected; the script was not executed.
5. FLUSH/STOP and successful ProcessTrace consumption can establish aspects
   of **transport closure**, not that every upstream scheduler/driver
   producer published every relevant transition through our cutoff.
   Consumer queues need their own drain; cancellation/CloseTrace must never
   be mislabeled complete. Stop delivery may take seconds, with no bound
   shown satisfying the existing live final-fence budget.

There is no justification here for certifying a quiet period, latest observed
timestamp, sequence field, zero ETW loss counter, controller heartbeat or
single queue fence as complete physical interval coverage.

## Queue revision and reopening criteria

NO_CHANGE remains installed. NR4's prepared four-pair device screen, full G1,
G2 and native/HTTP timings remain deferred. Device correctness, latency,
ceilings, convergence and measured transfer savings are unchanged/unknown.
No assurance-round credit or new performance claim.

Do **not** spend the next increment building a generic live collector or
more synthetic admission scaffolding under an assumed closure rule.
The minimum decision-relevant next evidence is a provider-/OS-/driver-scope
contract or authoritative implementation showing:

- existing-context/queue rundown membership and concurrent lifecycle
  reconciliation, with explicit completed request identity;
- producer publication through a common cleanup cutoff, including any
  staged SchedulingLog data, engine/queue modes and HAGS behavior;
- loss detection and bounded clock/watermark/consumer-drain semantics.

Without that, ETW remains a conditional research mechanism, not a qualified
admission source. Separately authorized qualification diagnostics could test
a justified contract against known preexisting/transient contexts, handle/
PID reuse, loss, delay and backlog, but cannot replace the contract with a
universal claim. Such diagnostics need explicit authority/preservation review;
none are run or authorized by these metadata results.
An independently isolated/platform alternative also needs separate approval
and scope-matched qualification; do not migrate, switch driver/display mode,
stop user work or whitelist foreign graphical contexts to bypass HOLD.
