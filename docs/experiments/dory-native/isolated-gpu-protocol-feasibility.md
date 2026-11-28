# EXP-ISOLATED-GPU-PROTOCOL-G0-001

## Decision

**A dedicated, headless, whole-GPU experiment host is a conditional
alternative worth qualifying. No such environment is presently supplied or
qualified.** Do not repeat the deferred ETW search or execute NR4 yet.

This is a protocol feasibility assessment, not an approved admission mechanism.
GPU use on the current PC is already permitted; the missing authorization is
for a particular isolated environment/access policy and any provisioning,
reboot, expenditure or code transfer it requires. No further blanket GPU
permission is needed.

The prepared four-pair screen remains isolated and unexecuted. No process,
driver, display, hypervisor, access-control or runtime setting changed.

## Alternatives against the existing gates

| Alternative | Exclusion / preservation result | Decision |
|---|---|---|
| Private Job/process, CUDA stream, visibility mask | Restricts our process/lifetime or device selection, not other processes' device access. Existing Job containment remains useful cleanup, not isolation. | Reject as sole ownership proof |
| Container or WSL on current GPU | No whole-device assignment/exclusion proof supplied. Running CUDA in a container does not establish absence of host graphics/gaming clients. | Reject as sole ownership proof |
| CUDA exclusive-process compute mode | NVIDIA documents a compute-context restriction, not this campaign's all-process/all-engine attachment exclusion. Support on this installed product/mode is unverified. Changing it requires separate authority. | Insufficient alone; do not set it |
| Dedicated/headless bare-metal host | Can potentially enforce absence of unowned device clients by controlling access before work begins, rather than infer it from samples. “Dedicated” label or idle screenshot is insufficient. No access/inventory/enforcement evidence supplied. | Preferred conditional qualification route |
| Whole-device VM passthrough | Could exclude host clients from assigned physical device, subject to platform/vendor support and all associated functions. Guest desktop/agents can still compete. Reassignment/host access must be controlled throughout. | Conditional, higher setup/preservation cost |
| Local maintenance boot on this PC | Could provide a separately qualified headless environment, but reboot/display changes interrupt current work and invalidate process/boot-local identities. No approved maintenance window or recovery method. | Defer; do not reboot or switch modes |
| Shared cloud vGPU / ordinary GPU rental | Guest-visible exclusivity does not prove exclusive physical GPU or shared-engine/power/cache isolation. No provider tenancy guarantee supplied. | Reject as currently unspecified |
| Close game and poll for idle | Does not solve desktop attachment or between-sample coverage; changes user activity without an approved plan. | Not an admission protocol |

These dispositions do not assert that all containers, VMs or cloud products
are incapable of suitable isolation; they reject unsupported equivalence.
No feasibility score compensates for an unresolved hard gate.

## What the alternative must prove

Replace the *source of physical evidence*, not its required meaning. A reviewed
exclusion-by-construction protocol must establish:

1. **Scope/identity:** full relevant device inventory of the experiment
   environment; physical GPU/PCI/UUID, boot/driver/topology generation and
   worker-local mapping. Account for all access paths/functions/engines,
   host/hypervisor and guest clients. Do not narrow the current all-device
   contract to CUDA0 or reuse this PC's LUID in another boot/host.
2. **Startup closure:** no preexisting unowned device handles, contexts or
   queued work at the sealed start boundary. Preventing new opens alone does
   not revoke existing handles. A reservation name is not this proof.
3. **Enforced ownership:** deny new foreign device attachment throughout the
   generation, including desktop/video/telemetry agents and inherited handles;
   bind the exact controller and authorized worker roots. Define the trusted
   OS/admin/hypervisor boundary explicitly; a guest cannot attest the host
   merely by seeing no processes. Mere user promises plus polling do not
   replace enforcement.
4. **Revocation/failure:** fail closed on lease expiry, access-policy drift,
   reboot/topology change or controller loss. Terminate only owned work;
   confirm context/work cleanup before release. Unknown or overdue cleanup
   invalidates the generation; do not reset the GPU or steal another client.
5. **Final fence:** retain exclusion through worker/context cleanup and the
   common cutoff. Produce independently qualified evidence that exclusion
   held through that cutoff before reopening access. An enforcement receipt
   must not be fabricated into a synthetic `coverage.complete=true`.
6. **Budget:** prove bounded reads, observation freshness, revocation and
   finalization against current read0.5s/age0.9s/gap0.75s/final≤1s defaults and
   global deadline, or submit a separately justified protocol revision for
   review. Administrative reservation alone supplies no latency bound.
7. **Preservation/rollback:** leave this PC's installed serving/reference and
   user processes untouched. A remote system needs an explicit preservation
   scope; do not forge local installed-runtime provenance in remote receipts.
   Preapprove recovery, access restoration and cleanup on the experiment host.

No existing module is claimed to implement these obligations. The actual
`MonitorState` demands qualified coverage plus ownership; CPU-only admission
rejects CUDA, the process adapter refuses native execution, and native `main`
unconditionally returns HOLD. A new platform does not remove those blocks.
Reviewed implementation and qualification must precede activating them.

## Minimum qualification before the prepared screen

First obtain a named environment and explicit owner grant, then inspect it
read-only under that grant. Qualify the actual enforcement mechanism using
controlled adverse attempts: preexisting handles, forbidden transient
attachments, child inheritance, owner/controller loss, policy changes,
expiry, delayed cleanup and finalization. Unknown host-level access,
unobserved reset or shared tenancy fails qualification.

These are proposed tests, **not performed or passed tests**. Restrict adverse
tests to an authorized disposable environment; no deliberate interference
with gaming or installed inference.

After scope-matched qualification, implement reviewed native admission,
request binding and process wiring in isolation. This changes artifact hashes:
rebuild both macro0/1 workers and re-extract final kernel identities; do not
claim the old Windows EXEs remain identical after enabling their main.
Linux needs new builds and process-containment qualification instead of
pretending Windows Job-object evidence transfers unchanged.

Then run only the existing four paired fixtures:
`NR4-G1-009,098,028,100` (eight starts total), serialized with predeclared
balanced macro order and no automatic rebaseline/retry. Reuse fixture/source
evidence only when hashes/scope match. Check dispatch, complete output buffers,
finite values and bitwise reference/candidate equality; reject on mismatch,
preserving failures. Applicable numerical gates remain absolute≤0.001,
RMSE≤0.0001, cosine≥0.99999999 and exact top1; bitwise finite equality is the
stronger focused comparison. No tolerance relaxation for a different host.

A pass is a falsification-screen pass, **not full device G1**, full-model
correctness, G2, integration or promotion. Do not collect performance claims
from these eight correctness starts. Full corpus still entails256 starts/
at least32 eight-start generations under the present cap. Expansion requires
the screen result, valid finalization and renewed authority as applicable.

Results on another GPU/compiler/OS are scoped to that environment. They do
not establish RTX5080/621.40 timings, installed-Windows serving latency or a
transferred gain without matched evidence. No weights/model upload is needed
for these synthetic fixtures; any source/fixture transfer still needs approval.

## Primary references and verification

- [NVIDIA nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/index.html):
  Compute Mode restricts compute contexts; driver-model changes require
  administrator privileges and may restart drivers. Rolling documentation
  is not a product-specific capability qualification. No setter/query run.
- [Microsoft DDA deployment](https://learn.microsoft.com/en-us/windows-server/virtualization/hyper-v/deploy/deploying-graphics-devices-using-dda):
  snapshot`441b3ee58db52aee5b8a863a32d3afeb7125243a` specifies Windows
  Server2016+ host, administrator rights, device disable/dismount/assignment
  and vendor compatibility checks. Those prerequisites are not established
  for this machine. No DDA commands or survey script executed.
- [Microsoft WSL GPU guide](https://learn.microsoft.com/en-us/windows/wsl/tutorials/gpu-compute):
  snapshot`7b28cc1ee9b8ff672ada5e1c6c326d3573d703e5` describes GPU access
  and Docker setup, not a whole-physical-device exclusive lease.
- `isolated-gpu-protocol-feasibility.json`: exact current gate/plan identities,
  evidence obligations, authority and decision. Validation checks file hashes,
  dormant native main, original screen size and unchanged execution gates;
  no new device qualification or runtime tests are claimed.

## Blocking user input

To advance this route, the user must identify an available **dedicated
headless GPU host** (or authorize planning a specific maintenance/whole-device
VM alternative). Need owner-approved access method, hardware/OS, exclusive
window, transfer permission and any cost limit. Do not provision, spend money,
ask for secrets in chat or modify this PC based on general GPU-use permission.

Until that choice/access is supplied, stop here: no qualified alternative
environment exists in the accessible evidence. Optimisation remains incomplete;
NO_CHANGE, strict reference, rollback and deferred recipient campaigns remain.
