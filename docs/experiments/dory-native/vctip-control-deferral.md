# EXP-VCTIP-CONTROL-REVIEW-001 — scoped findings; compile deferred

Baseline `cdd29206a38b3f2c97f47a5799eb3bd314c2123d`; E153/M18.
Requirements R1 preservation,R2 useful gain,R3 minimum discriminators,
R4 evidence scope,R6 deferred recipients,R9 incomplete closure.

**No applicable documented per-build control was established for the observed
private MSVC14.44.35207 x64 residual. No targeted setting change is qualified;
do not repeat compilation.** This is a bounded negative applicability finding,
not proof that no such control exists. NO_CHANGE remains deployed.

**Practical diminishing-returns stop:** recent work on this search branch has
added tooling/qualification without a new verified speedup. Park the branch
and stop automatic follow-on investigations. This is a qualitative
engineering-budget decision, not a measured bound on remaining engine benefit
or proof of hardware/global convergence.

The installed Dory already includes previously qualified optimizations.
This experiment concerns **additional, unqualified** selective-restore work;
it neither removes the installed advances nor establishes a new gain.

Subsequent user direction: **integrate/commit verified recent work and pause
development**. Tooling/evidence are retained without experimental engine
promotion. All optional next actions below are backlog only,requiring an
explicit request to resume. There is no active compiler/GPU/timing task.

The additional request to update experimental engines was assessed against
qualification:recent increments add tooling/tests/evidence,not a newly
qualified engine binary. Core Dory/CUDA sources checked against qualified
native revision `1af3c5d5` have no diff. Unqualified hooks/selective-restore
artifacts are therefore retained as experiments,not installed as runtime
updates. No other model engine or active serving process is changed.
This source comparison is not a fresh observation of an installed process.

## Reviewed documentation and applicability

| Source/control | What the accessible evidence establishes | Decision |
|---|---|---|
|Microsoft Learn: Visual Studio Customer Experience Improvement Program|Documents IDE privacy UI and machine-wide Build Tools `HKLM/.../SQM/OptIn` settings. Distinguishes optional from required diagnostic collection. Does not give this review a per-build direct-compiler process-lifetime guarantee|No registry/UI/policy change; outside scoped control and not a demonstrated zero-residual fix|
|LibreOffice development article: `VSCMD_SKIP_SENDTELEMETRY=1`|Shows the actual `VsDevCmd.bat` conditional around launching its PowerShell telemetry sender|Documented script-level mechanism, but that script is absent from the sealed setup; cannot claim applicability to the observed compiler child|
|Developer Community/search lead: `VSTEL_OPT_OUT`|Search results discuss an ARM64 MSVC14.50 question, including whether the variable is officially supported. Full community-page fetch failed decoding; authorship/support/version semantics not established|Unverified lead, not a supported14.44x64 control. No flag experiment|
|Third-party removal/global-policy workaround|A blog reports registry opt-out did not stop all process creation and removes `vctip.exe`|Not a vendor per-build contract. Do not remove/rename binaries, change global policy or kill unrelated instances|

Sources consulted in the completed review:

- Microsoft Learn:
  https://learn.microsoft.com/en-us/visualstudio/ide/visual-studio-experience-improvement-program?view=visualstudio
  (page metadata updated2026-10-08,source commit
  `c273277c806c59b673b28d9b5c4db1b1a7e9f7d0`; metadata is not a separately
  verified source checkout).
- LibreOffice development article:
  https://dev.blog.documentfoundation.org/2023/02/21/telemetry-required-ask-users-first/
- Unverified community leads:
  https://developercommunity.visualstudio.com/t/what-is-vctip-and-how-to-disable-it/416745
  and https://developercommunity.visualstudio.com/t/11157272
- Third-party counterexample:
  https://fekir.info/post/disable-vctip-for-good/

Search snippets and a Microsoft-hosted community domain alone do not establish
a vendor-supported compiler control. No new external issue/support submission
was made. Collection opt-out must not be equated with prevention of process
creation or successful Job retirement.

## Bound local evidence

`c/tools/dory_vctip_control_review.py` reads the actual sealed setup and five
named binaries only; it never runs a compiler or changes environment/settings.

- `setup_x64.cmd` contains environment assignments only: no `VsDevCmd`,
  `vcvars` or either suggested control name.
- Exact ASCII/UTF16LE occurrences of `VSCMD_SKIP_SENDTELEMETRY` and
  `VSTEL_OPT_OUT` are0in each of `cl.exe`,`c1.dll`,`c1xx.dll`,`c2.dll` and
  `vctip.exe`. File identities, including the observed residual's disk hash,
  match the scoped toolchain.
- This is only an exact-literal probe, not decompilation or exhaustive
  dependency analysis. Names could be constructed, differently encoded or
  handled elsewhere. **Absence is not proof that a runtime control cannot
  exist**, nor proof either flag is harmless or effective.

Nine bindings preserve setup, five binaries, residual receipt and tool/tests.
Private result:
`Temp/opencode/dory-vctip-control-review-v1/review.private.json`,
SHA `78c42182c794d0b55df24c24fcf405d4233585fa454a7f5e4580970095a2be35`.

```
documented_applicable_per_build_control_established: false
targeted_change_qualified: false
compile_retry_allowed: false
registry_changes_allowed / executable_removal_allowed: false /false
compiler_attempts / GPU_runs / timing_runs: 0 /0 /0
```

The review's procedural pass is **not** a passing build. E151/E152's failed
Job gates, all earlier failures and consumed claims remain unchanged.
No grace extension, compiler flag sweep, global opt-out, service change or
selective cleanup exemption was attempted.

## Verification

Retained source-matched results:

```
python -m pytest tests/test_dory_vctip_control_review.py -q
3 passed, 7 subtests passed in 0.16s
```

Combined E152 suites plus this review:
**88 passed,146subtests passed in2.27s**.
The published code/test hashes match the nine-file private receipt; no new
compile or experiment rerun is needed to publish this completed result.
Tests cover script/control scope separation, ASCII/UTF16 literal counting
without semantic inference and hard refusal of retries/global changes.

## Re-rank against NO_CHANGE

This is an engineering/information ordering, not a fitted success probability
or gain forecast. No matched removable end-to-end fraction is available for
these new candidates, so no numeric Amdahl speedup or saved development-hour
claim is warranted.

| Disposition | Mechanism/action | Why / minimum reopen evidence |
|---|---|---|
|**Deployment winner**|NO_CHANGE|Qualified installed packed/radix/prefix/arena runtime and rollback retained. No new candidate clears all gates|
|Optional information action,not automatically queued|Serving-boundary/workload evidence applicability review (M13), using retained actual-default receipts|Only if a new workload question makes the result decision-relevant: map observed workload blocks/metrics without subtracting unrelated clocks or re-running timing. Distinct from E139's invalid-prefix ownership-window map. No campaign selected|
|Focused correctness retained;performance blocked|Ordered first-byte tokenizer selector (M15)|Isolated G1 is reusable. Failed controls stay closed;5million source comparisons are not a measured CPU or request-latency budget. No integration or timing|
|Feasible bound,low implementation priority|Output buffer reuse (M17)|151byte bound proven on exact vocabulary,not a useful allocation-cost fraction. Do not repeat full-vocab checks or implement without new useful-cost evidence|
|**Park native work**|Selective valid-prefix restore (M18)|Logical subset feasible;large modeled bytes do not offset compiler/Job,PDL,pairing/router,cleanup,device admission and useful-workload gaps. Stop spending build attempts on unsupported controls|
|Startup backlog only|Immutable scale-upload staging|217uploads/220initialization waits are before READY. No direct warm-serving wait saving;do not build as a decode optimization|
|Blocked/deferred,not an active sweep|NR4 (M14),QNS,graphs/other exact-kernel research|Retain correctness/static evidence and exclusions. Independent controls or source/applicability gates unresolved;no candidate timing or graph implementation selected|
|Specific hypotheses closed|Invalid-prefix reclamation (M16),static score shrink,Q6rolling/grouping/BF16arithmetic neighbors|Retain prior eligibility,compiler and negative evidence. No assurance reruns or adjacent parameter searches|

The optional serving-evidence review is an **information discriminator**, not a
selected implementation or automatic next task. Its value would be avoiding further
engineering on unmeasured fractions or synthetic traffic assumptions.
If accessible receipts cannot establish a boundary, record UNKNOWN; do not
manufacture a real-workload rate from qualification cases.

## Frontier/reopen rules

M18 compilation is explicitly deferred. Reopen only with version/scope-matched,
applicable supported control evidence or a separately reviewed isolated-toolchain
proposal with new identity/preservation qualification. No such substitute
toolchain build or machine-policy change is authorized by this report.
A supported control would still not satisfy native/router/device/timing gates.

No new optimization experiment or automatic source/tooling follow-up is queued.
No native G1 or GPU/performance campaign is queued. Independent valid
controls remain mandatory before candidate timing; closed designs remain
closed. Transfer the control-scope exclusions and failure evidence,not an
opt-out recipe or gain;recipient campaigns deferred.

New qualified performance gains,G2–G5 acceptance,real-workload latency/VRAM
improvements,matched ceilings,measured engine/hardware convergence and transfer
savings remain unproven. The practical search-branch stop is explicit; it is
not a claim that further engine benefit has been measured negligible.
