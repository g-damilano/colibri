# R11 — exact gateway recovery and scoped replay

Date: 2026-11-30. Owner: g-damilano/colibri, feature/colibri-lmstudio. Parent: a3ef503f411657dbe01570316b736af1f35d2b7b. Previous immutable receipt: [R10](https://github.com/g-damilano/colibri/blob/a3ef503f411657dbe01570316b736af1f35d2b7b/integrations/lmstudio/RECOVERY-R10.md).

## Objective and authority

Use Colibri's independent inference engine through LM Studio, with equivalent model lifecycle convenience. Preserve the native engine, existing functionality and user-controlled resource ownership. No production merge, live installation, external network service or workstation mutation. Native lifecycle GUI parity remains an unverified product requirement. The supplied v0.3 Section 14 requires repository checkpoints and readback. Latest attached file adaptive-role-gated-v03.md could not be recovered (missing mounted path, no readable Files result, materialization 403). Use the full v0.3 directive in the preceding user turn; attachment identity/equivalence unverified. Canonical method versions remain unavailable/partial: use only the explicit supplied orchestration, objective recovery, constrained alternative selection, replay and same-model review as substitutes, not native CALR/CALR_ROUTE, RVR-CALR, INTERPRET, KICE, AKSA, DoE or INCREMENTAL execution.

## Source and custody

Source archive colibri-lmstudio-v0.9.zip, 130870 bytes; SHA-256 a8356f0368353b9b104e0e8f56d473eed9003f00a2fc55f4fe25496104d581ec; original 84-entry manifest SHA-256 f663de348465be9aaec730b9e7b4e2470e1597e05841339f167e69d134927172. Extracted locally and checked with sha256sum -c; all 84 entries match. The original manifest is mirrored unchanged under archive-v0.9.SHA256SUMS.txt; it enumerates the original package, not the current remote population. Actual archive remains in authorized private library. Direct git ls-remote failed again in this new execution environment: Could not resolve host github.com. No further unchanged DNS retries. Alternate exact blob transfer via GitHub connector succeeded before commit.

Native Colibri base e479104ae01bdc40ce81e675299b1d230891b321: recovered c/setup_flow.py blob 298ad5c9a8fd491f7a61186e609183a3c98dc6e6 (matches recorded profile authority); c/coli.cmd c4a40dcecdcb237295c37b832245999776ecb364; docs/api.md a646e970ded1f9e7507cd7372ecfa8bb37d5f285; LICENSE 17303f1b8e08ef6280318dd81dc418e8c5bfd340. No engine build or GPU inference. Do not assume the installed workstation version matches the base.

New archive members (exact local Git SHA-1 identities):
- gateway.py — 7043255991a953c9a9150a28775f80776ce3d352
- profile_env.py — 4e819666e3842d69bbd03efe37aefb8043e0dc8b
- config.example.json — b9e89232dba73b17aa8ece93c778cab419f3b118
- test_completion.py — 12968e525e9e64bc28f3b067c84fc337dca717d5
- test_gateway.py — 347a8f84936cba033b6d211d3c7edd948d1e11ab
- test_profile_environment.py — ca6aa49b40844f545d8399899939c22b2f387f41
- test_process.py — 4efa4b4a8f59b2a852e08122c4b61892b5302d5b

Retain R10 lifecycle.py and test_lifecycle.py. Source transfer now covers 9 original members plus the original manifest (10 of 85). New receipt, branch README and fresh log are not original archive members. The original archive README is different from the branch index; retain it separately during later transfer. Remaining 75 original members include plugin source and fixtures, setup/profile bridge, launch/session and host acceptance tools, documentation and prior evidence. Custody PARTIAL_REMOTE for the full package. Do not silently reconstruct missing members.

## Experiment and review

NO_CHANGE comparator: retain R10 and private archive; does not supply a remotely recoverable gateway. Selected: transfer the unchanged dependency-closed source/test subset by exact blob identities. No functional edits. Replay locally on extracted original source, Linux x86_64, Python 3.13.5, stdlib only. Command from integrations/lmstudio:

    python -m unittest -v test_lifecycle test_completion test_gateway test_process test_profile_environment

Observed 24/24 pass in 7.462 s. Log R11-gateway-tests.log, SHA-256 255d57c0d02a8ebc597c220a54668ac612029e20a800cf366b1ebc1c5f6c5550. The fixtures use local HTTP and disposable processes: catalogue without loading, JIT, reuse, idle expiry, explicit load/unload, invalid model, active lease eviction rejection, cancelled silent prefill cleanup, restart on same port, occupied-port refusal, completion evidence, and environment precedence. Actual real Colibri weights, Windows containment, GUI/SDK and GPU release NOT_RUN. No new full regression. No independent reviewer agent. No convergence credit.

## Module index and gate scope

- lifecycle.py: lifecycle state/lease; verified R10 owner source.
- gateway.py: loopback HTTP, generation forwarding, process ownership, cancellation, completion, shutdown; recovered original. test_gateway.py, test_completion.py, test_process.py exercise only selected paths.
- profile_env.py: allowed native saved environment defaults; test_profile_environment.py; native setup source verified as above.
- config.example.json: placeholder-only manual config; no credentials or actual local paths.
- Plugin, setup bridge, launcher, host acceptance, additional regression and historical evidence remain held on remote transfer; original manifest gives exact SHA-256 for each. Do not run example config without replacing placeholders and checking host.
- G00 partial (attachment and named methods); G01–G05 scoped objective/architecture retained; G06/G08/G09 PASS_SCOPED for 24 local tests; G07/G13/G14 HOLD actual UX/host; G10 observed log and manifest; G11/G12 exact recovery before reimplementation; G15 open. G16 and G17 remain HOLD for entire integration. For R11 subset, require branch commit plus exact readback and current default-branch pointer before scoped persistence credit; intended Windows/SDK environment replay not demonstrated.

## Next frontier

1. Transfer the dedicated plugin, profile/setup bridge and session/host acceptance tools with complete corresponding fixtures, followed by historical logs and documentation. Transfer unchanged bytes; verify original manifest, never expose host config or secrets.
2. Replay full fixture suite and build against pinned installed LM Studio SDK on a compatible host; execute actual Colibri on dedicated idle Windows system and record cancellation/VRAM release evidence.
3. Determine documented native control and catalogue integration, including resource ownership arbitration, without replacing protected lifecycle objective with mere generation connectivity.

Cost observation: source reconstruction avoided; targeted replay 7.462 seconds; direct Git transport unavailable, exact connector transfer required. No measured end-to-end development throughput improvement. Same-model role review, no user acceptance inferred.
