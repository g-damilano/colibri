# FIX-DORY-CONSOLE-001: suppress the Dory engine console

User report: the experimental desktop shortcut opens a disruptive command/
PowerShell/Terminal window **when Dory loads**, not just on desktop startup.

## Cause and minimal repair

Read-only window enumeration found a visible WindowsTerminal window titled
with`c/dory-optimized/dory.exe`; its Dory process was a direct child of the
installed API Python process. The shortcut already used hidden PowerShell.

`Engine.__init__` created a new Windows process group but did not suppress the
console of Dory's console-subsystem executable. Add`CREATE_NO_WINDOW` **only**
for Windows Dory. Preserve the process-group isolation, binary protocol pipes,
buffering, arguments, environment and other families/platforms.

No shortcut/desktop executable change or native engine rebuild is needed.

## Installed update and preservation

The installed gateway matched the pre-fix repository source after newline
normalization. One source file was backed up and patched:
`Colibri/v2.2.0/c/openai_server.py`.
Persistent guarded rollback is under the private Colibri backup directory
`dory-console-window-20261128T152820Z`; its default mode is a read-only dry run.

The API had stopped during diagnosis. No running session was stopped, model
switched or app restarted by the fix. It applies on the next normal Dory load.
Weights, authentication, registrations, shortcut, CPU reference and optimized
native binaries remain unchanged; qualified DLL hash is still`1233173a…`.

## Verification

`dory-console-window-tests.json`: **45 tests/55 subtests pass**.

- Windows Dory gets`CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW`.
- Other Windows families keep the old flags; non-Windows Dory is unchanged.
- Pipes/buffering remain unchanged.
- Existing installed-profile, actual Python transport and dispatcher tests pass.

`dory-console-window-installed.json` verifies installed-source readback and
uses the **real installed Engine constructor/dispatcher** with a real CPU-only
console-subsystem Python protocol stand-in:

- actual creation flags`0x08000200`;
- child's`GetConsoleWindow()` returns **0**;
- protocol text/count match and child exits0;
- guarded rollback dry run passes.

The first stand-in mistakenly wrote plain READY rather than the binary
sentinel and stalled startup. Only the owned CPU verifier/children were
terminated; the corrected, bounded rerun passed. This was a test-fixture
failure, not Dory/GPU inference.

No weights or CUDA context were loaded for this verification. No live Dory
reload was forced; actual model-load observation is left to normal use.
This is a Windows lifecycle repair, not a throughput or numerical gain.
