# Experimental Colibri integration for LM Studio

Owner branch: feature/colibri-lmstudio. Start with [R11](RECOVERY-R11.md), then [R10](RECOVERY-R10.md). The gateway and lifecycle source are recovered verbatim from v0.9. The original [archive manifest](archive-v0.9.SHA256SUMS.txt) covers the full package, not just the files published here.

## Reproduce the scoped gateway fixture suite

From this directory, Python 3.11+ (tested 3.13.5), no external dependencies:

    python -m unittest -v test_lifecycle test_completion test_gateway test_process test_profile_environment

See [actual R11 log](R11-gateway-tests.log). The gateway exposes the loopback model catalogue, health, explicit runtime load/unload, and OpenAI-compatible chat completions. Configuration example contains placeholders, not an installed host profile. Do not start a real engine before full host qualification.

## Remaining custody and qualification

The dedicated LM Studio plugin, setup bridge, session launcher, full host acceptance runner and other archive evidence are not yet mirrored. The original archive remains in private custody. Native LM Studio model-management control parity and real Windows/Colibri/GPU operation are unverified. No engine or upstream release changes. Keep integration and production branches separate.
