# Experimental Colibri integration for LM Studio

Owner branch: feature/colibri-lmstudio. Start with [R12](RECOVERY-R12.md), then [R11](RECOVERY-R11.md) and [R10](RECOVERY-R10.md). Gateway, lifecycle and generator sources are recovered verbatim from v0.9. The original [archive manifest](archive-v0.9.SHA256SUMS.txt) covers the full archive, not just the mirrored 24/85 members. This index replaces the prior branch index, not the archive README.

## Reproduce the scoped gateway fixture suite

From this directory, Python 3.11+ (tested 3.13.5), no external dependencies:

    python -m unittest -v test_lifecycle test_completion test_gateway test_process test_profile_environment

See [R11 log](R11-gateway-tests.log). Loopback model catalogue, health, runtime load/unload and OpenAI-compatible chat completions are present. Configuration example is placeholder-only.

## Reproduce the recovered generator transport and catalogue

With Python 3.13.5, Node 22.16.0, TypeScript 5.8.3:

    tsc --target ES2022 --module commonjs --lib ES2022,DOM --strict --esModuleInterop --skipLibCheck --outDir plugin-tests/build plugin-overlay/src/runtime.ts plugin-overlay/src/catalogue.ts
    python -m unittest -v test_plugin_catalogue
    node --test plugin-tests/catalogue.test.cjs plugin-tests/runtime.test.cjs

The compiled file hashes match the original manifest; see [R12 evidence](R12-plugin-replay.log). The plugin wrapper and its [instructions](plugin-overlay/README.md) are present as candidate source, not SDK-qualified. Parent package QUICKSTART.md referenced there remains in the private original archive. No package lock is available. Do not run an installed or real inference engine from this partial recovery before host acceptance.

## Remaining custody and qualification

Native setup bridge, session launcher, host acceptance runner, remaining original tests and archive evidence are not yet fully mirrored. Retrieve the original private archive by its R10/R12 hash. Native lifecycle controls, actual LM Studio SDK compile and real Windows/Colibri/GPU operation remain unverified. Preserve independent owner branch; no engine or upstream release changes. G16/G17 full product HOLD.
