# R19 — actual 180-second expiry and owned idle-memory reclamation

Parent: `e2082f4eb8140ad9ace02917e1aa3a90118ca74b`; default index at start:
`fe1b0f0421b8b32983a21ad3f86ff4752bbb0ae3`. Both heads were rechecked before
and after execution. R18 native regression was retained, not rerun.
Continue the protected requirements and exact supplied v0.3 authority in R13–R18.
Standalone CALR/CALR_ROUTE, RVR-CALR, INTERPRET, KICE, AKSA, DoE and INCREMENTAL
procedures remain unavailable; no native execution of them is claimed.
Actual operations: explicit requirement preservation, targeted baseline/post-expiry
measurement, source-defined lifecycle reuse, and sequential same-model review.

## Experiment and safety

The user's next-step directive explicitly requested actual 180-second expiry.
Native LM Studio and Ollama each reported zero loaded models, both test ports
were free, and initial GPU utilization was 0%. No native model or unrelated
service was evicted. Reused the existing private profile unchanged: gateway
8001, engine 8000, one exact model alias, idle TTL **180**. No model download,
weight copy, PATH change, runtime selection change or GUI interaction occurred.

`idle_acceptance.py` reuses the production `Gateway`, `Controller`,
`ObservedEngine`/`ProcessEngine`, stream parser and process-identity observer.
It performs one cold and one warm real Colibri request, checks the same process
was reused, then observes idle expiry. It uses `time.monotonic` directly: no
substituted clock, shortened TTL, manual eviction or request at the expiry
boundary. A readiness check after 170 seconds does not acquire a controller
generation lease or reset its idle time. The expiry worker uses the production
0.5-second check cadence. This is an in-process host probe, not a GUI,
`launch_session.py` console-shutdown or full generator acceptance test.

The new probe bounds its response observation at 120 seconds plus startup for
the cold arm; the profile/engine settings are not changed. A missing creation
identity, early expiry, failed cleanup or surviving owned identity fails the
experiment. Read-only preflight and receipt exclusive-create are retained.

`windows_memory.py` records only requested owned processes, their creation
identities, working sets and WDDM dedicated-memory counters. It refuses arbitrary
PID strings, excludes reused PIDs, and reports missing counters as unavailable,
never as zero. A real self-process smoke check established correct creation-time
matching and the availability of the counter query. Six focused unit cases
passed; an initial 0.014-second run was repeated once after the observation
timeout change to capture a clean log (6/6 in 0.011 seconds). These are
instrumentation tests, not synthetic 180-second product acceptance or clean
convergence rounds. Existing runtime source and unaffected fixture suites were
not changed or redundantly replayed.

## Actual host result

Read-only preflight exit **0**; real live probe exit **0**.
`evidence/R19/idle-live-redacted.json` is derived from the actual private host
receipt, not from fixtures. The original SHA-256 is
`9f7a3cedf62b4adda1a9abc09a04aa2fd5bb447519efa2f350dd5d862317bda2`.

- Cold and warm actual Colibri streams completed. Exactly one engine start.
- Same root process reused; two owned creation identities were recorded.
- Model remained ready/resident at **170.178492 seconds** after final completion.
- Expiry entered owned stop at **180.374949 seconds**, requested by the expiry
  worker, not by final test cleanup.
- Observed state: idle → unloading at **180.578097 s** → unloaded at
  **185.499080 s**. Telemetry and cleanup latency are included in the latter;
  do not describe it as instantaneous unloading at exactly 180 seconds.
- Final state: unloaded, active=0, TTL=180, no fault.
- Stop observer and fresh post-run creation-identity check: **no survivors**.
- Request handlers drained; controller cleanup true; test ports 8000/8001 free.
- Parent fingerprint check confirmed the private profile was unchanged.

### Measured memory

| Phase | GPU-wide used (MiB) | Owned engine WDDM dedicated (MiB) | Engine working set (MiB) |
|---|---:|---:|---:|
| Before load | 2194 | no engine yet | no engine yet |
| After warm completion | 8930 | 6735.585938 | 7494.023438 |
| Retained after 170 s | 8928 | 6735.585938 | 7493.988281 |
| Expiry stop entry | 8928 | 6735.585938 | 7493.988281 |
| After expiry | 2193 | owned process absent, not a measured zero | owned process absent |

The launcher working set was about 50.3 MiB, with no dedicated-GPU sample;
absence of that counter is not recorded as zero. Both owned processes disappeared.
GPU-wide memory decreased **6735 MiB** from stop entry and returned to within
**1 MiB** of its before-load sample. The owned engine's dedicated counter was
**7062773760 bytes** (6735.585938 MiB, approximately 6.578 GiB).

Together, identity-qualified allocation evidence, process exit and near-baseline
GPU-wide usage support **PASS_SCOPED for idle process-associated RAM/VRAM release
on this host**. This is stronger than listener disappearance alone. It does not
establish exclusive private physical-byte accounting, cleanup during loading/
prefill/decode cancellation, active service shutdown, other models or other hosts.
Working-set pages can be shared and OS file caching can remain after exit; no
cache flush or whole-system RAM-baseline claim was made.

Microsoft's WDDM/Task Manager explanation was read:
https://devblogs.microsoft.com/directx/gpus-in-the-task-manager (2017-07-21).
It describes dedicated memory as VRAM on discrete GPUs and warns that per-process
figures can include cross-process sharing. Do not sum them as unique physical
memory. The native WDDM counters and `nvidia-smi` global totals are kept separate.

## Postchecks, custody and gates

Native LM Studio remained authenticated/available: HTTP 200, catalogue 22,
loaded instances 0. Ollama loaded-model count 0; listeners 1234/11434 preserved.
Native runtime-list hash remains the R18 value
`d168ff6075aa23436ff2bea8619e9891dbaf5abb5b5b599dc0878d2328bcffe5`.
No native inference regression rerun was needed to establish service preservation.

Public: both runner modules, focused unit tests/log, actual redacted preflight/
live receipts, source/environment hash inventory and postcheck summary. Original
profile, native logs and complete host receipts remain RESTRICTED privately.
Derivatives remove unrelated compute PIDs and raw system-monotonic timestamp,
preserving owned identities, elapsed times, measurements and negative/missing
counter information. Credentials, model paths and inference text are not uploaded.

G06/G08 PASS_SCOPED for actual configured 180-second API idle expiry. G09 prior
native inference evidence retained; current native services/runtime preserved.
H06 idle-owned process and associated memory reclamation PASS_SCOPED as above.
G00 canonical methods partial; G07/G13/G14/G15 and full G17 remain HOLD.
G10 actual-duration and measurement limits explicit; G11 WDDM attribution gap
reduced; G12 one focused real-duration run, no duplicate broad benchmark.
G16 pending exact readback and current default index. This is one scoped
increment, not full native-equivalent operation or artificial convergence.

## Ranked frontier

1. Required now: real two-model switching and targeted loading/prefill/decode
   interruption, safe tool calls and active shutdown, retaining process/memory
   evidence and fail-closed behavior. Do not reuse idle success for those gates.
2. Required for GUI work: empty disposable LM Studio chat and an authorized
   interaction window; existing draft remains untouched. Verify actual settings,
   inference and native-versus-generator controls; registration is not parity.
3. Required: execute the preserved LAN comparator against the dedicated generator
   with nonprivate test input and declared settings/abort/logging differences.
4. Required for full delivery: resolve remaining native catalogue/lifecycle
   mechanism and methodological/source qualification holds, update G16/G17 and
   retained ranked frontier. No production merge or uncontrolled deployment.
