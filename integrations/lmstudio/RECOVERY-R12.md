# R12 — exact generator source and catalogue recovery

Date: 2026-11-30. Owner: g-damilano/colibri, feature/colibri-lmstudio. Parent: d28febb196bb9b68a04293728696ebe6ac846a8a. Prior [R11](https://github.com/g-damilano/colibri/blob/d28febb196bb9b68a04293728696ebe6ac846a8a/integrations/lmstudio/RECOVERY-R11.md). No functional changes, production merge, deployment, installation, native model load or human acceptance.

## Objective and authority

Operate Colibri through LM Studio with native-equivalent practical model lifecycle convenience, preserving existing inference engine capabilities and native LM Studio operation. Do not equate the generator interface with native runtime registration. The recovered author directive ADAPTIVE ROLE-GATED DEVELOPMENT ORCHESTRATION v0.3, attachment adaptive-role-gated-v03(8).md, SHA-256 8e0522f9b5df3687e38c91e98cf664eae46203f2e3ab8d42b6d6277495628dd7, supplies Section 14 and G16/G17. Exact local attachment now readable; prior attachment equivalence not inferred. Preserve private directive custody. Canonical standalone CALR/CALR_ROUTE, RVR-CALR, INTERPRET, KICE, AKSA, DoE and INCREMENTAL files/versions remain unresolved from prior retrieval; do not rebrand explicit v0.3 recovery, controlled NO_CHANGE replay and scoped same-model review as native method execution. No independent-agent review or measured STE100 conformance.

## Custody and transfer

Recovered the complete original v0.9 ZIP (130870 bytes, SHA-256 a8356f0368353b9b104e0e8f56d473eed9003f00a2fc55f4fe25496104d581ec); all 84 manifest entries passed. Original [archive manifest](archive-v0.9.SHA256SUMS.txt), SHA-256 f663de348465be9aaec730b9e7b4e2470e1597e05841339f167e69d134927172. Exact source archive is available locally this round; private library custody previously recorded in R10/R11. Full remote archive transfer remains pending. Use the manifest, not a chat summary. The following fourteen archive members were submitted as UTF-8 blobs and the returned Git blob SHA-1 matched each independently calculated local Git blob identity before branch commit:

- plugin-overlay/README.md — 54c0a9df12e239c23b813d212c6003611dfff987
- plugin-overlay/manifest.json — 2af59ec438534f31abde2f774c356e42529bc292
- plugin-overlay/package.json — b0cb1a05b9345b83179a8bd558b60c6f84430e78
- plugin-overlay/src/catalogue.generated.ts — ec2269ce823741d3ae0b6fc849205caededf7eb9
- plugin-overlay/src/catalogue.ts — 4120421fd32e828645392156bc603cf8d30e12c5
- plugin-overlay/src/config.ts — 0ac9052a9a04cae064cb1db81c608076278f8341
- plugin-overlay/src/generator.ts — 4cb1f7b838c3a1a878ef00c16a2b11f1dfabd11c
- plugin-overlay/src/index.ts — da9ecdfe4487f1d42d20446e11b576d8d35d30d4
- plugin-overlay/src/runtime.ts — d9e3000f53444bddce79c84b2aac4698d3085ca9
- plugin-overlay/tsconfig.json — 138a339391a0c45ca22c108998cc81ca9eb793b6
- prepare_plugin.py — 33b61238f24ff20bb592d72d572fa96fb7386cf1
- test_plugin_catalogue.py — dc59bd66170b94a8a72e7e4f1f72a341b840dae5
- plugin-tests/catalogue.test.cjs — f9379def689fc5d7f0fe1825ef26bf47dad800a1
- plugin-tests/runtime.test.cjs — 5c54bd35d41770e2a96fd44c2433f8cc7668cb54

R10/R11 already mirror 10 original members including the manifest; this increment targets 24/85 original members in total. Generated JS is not copied as source: exact compilation replay produces both original archived SHA-256 values (below). Other 61 members remain unmirrored, including native setup bridge, host acceptance and launch supervisor, remaining fixture tests/integrated experiment drivers, original package README/QUICKSTART/HOST-ACCEPTANCE/PROGRESSION, historical evidence and compiled JS. Branch README is a recovery index, not the original archive README. No host configuration, secrets or raw private conversations transferred. Previous direct Git transport DNS failure retained; do not repeat unchanged failure conditions. Connector blob transfer is the bounded alternate route. No claim of complete source licensing review, dependency resolution or native host installation.

## Reproduction and observed evidence

NO_CHANGE comparator: original v0.9, unchanged. Replay from extracted archive root with Python 3.13.5, Node 22.16.0 and TypeScript 5.8.3 on Linux:

    tsc --target ES2022 --module commonjs --lib ES2022,DOM --strict --esModuleInterop --skipLibCheck --outDir plugin-tests/build plugin-overlay/src/runtime.ts plugin-overlay/src/catalogue.ts
    sha256sum plugin-tests/build/*.js
    python -m unittest -v test_plugin_catalogue
    node --test plugin-tests/catalogue.test.cjs plugin-tests/runtime.test.cjs

Observed compiled SHA-256:
- catalogue.js cb0c71272340ade0d275f3eaf89bbd2c0ed99b0725edea3dc5bdc5debee503f1
- runtime.js ea350c825cc029a116bb2292bf1201e8ab84777bba3ffc224822fe683cb43904

Both match the original archive manifest. Python 6/6 passed in 0.009 s; Node 17/17 passed, 0 failed, 0 cancelled, 0 skipped, duration 430.220309 ms. See R12-plugin-replay.log for observed output. The recovered test paths exercise catalogue validation and escaping, exact selection, no silent fallback, loopback-only URL, inference parameters, discovery/response abort, SSE UTF-8 fragmentation and completeness, tool assembly, manual lifecycle routes and errors. This is a local replay of the original exact bytes, not an SDK build or native host qualification. Prior R11 24/24 Python tests are separate evidence, not newly rerun here. Direct SDK dependencies pinned in package.json; no resolved transitive lock, LM Studio executable absent. Host and Windows/GPU acceptance remain HOLD.

## Role/gate reconciliation and frontier

Coordinator selects exact source recovery rather than duplicating product work. Interpreter preserves lifecycle parity target. Research/architect recover existing contracts; developer transfers identical source, no functional edits; same-model reviewer checks archive identity, build hashes, test outcomes and remote commit readback. G00 partial (named methods and dependency/licensing holds); G01–G05 retained scope; G06/G08/G09 PASS_SCOPED for 23 catalogue/transport tests; G07/G13/G14 real host HOLD; G10 checksums and replay observed; G11/G12 avoid redundant implementation; G15 open. G16/G17 remain HOLD for complete product. Scoped persistence requires commit, readback and current default-branch index; report actual hashes after commit, not guessed future SHA. G17 native SDK/Windows intended-environment replay not demonstrated. No convergence credit.

Next: transfer unchanged remaining source (setup_bridge.py, host_acceptance.py, launch_session.py and their original fixtures, integrated drivers); then original documentation and permitted negative/positive logs. Prefer one authenticated local checkout transfer verified by manifest and remote readback over repeated manual file copies. Establish actual SDK build and Windows Colibri acceptance with physical VRAM release; only then assess native UI controls and cross-engine resource ownership. Preserve all prior receipts. Cost observation: exact recovery avoids reimplementation; measured test durations above, no measured productivity improvement.
