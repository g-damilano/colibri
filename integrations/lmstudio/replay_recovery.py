"""Replay only the recovered R12 subset. This is not host acceptance.

Run with Python 3.11+: python replay_recovery.py --node <node executable>
First resolve plugin-overlay/package-lock.json with npm ci --ignore-scripts.
Outputs contain fixture names and public source hashes, not host configuration.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "evidence" / "R13")
    args = parser.parse_args()
    if (args.output / "receipt.json").exists():
        raise SystemExit("Keep prior evidence. Select a new --output directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "archive-v0.9.SHA256SUMS.txt"
    if digest(manifest) != "f663de348465be9aaec730b9e7b4e2470e1597e05841339f167e69d134927172":
        raise SystemExit("Original manifest identity mismatch")
    records = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        # The branch README is an index, not the archived README.
        path = ROOT / name
        state = "UNAVAILABLE"
        observed = None
        if name == "README.md":
            state = "UNAVAILABLE_ARCHIVE_README"
        elif path.is_file():
            observed = digest(path)
            state = "MATCH" if observed == expected else "MISMATCH"
        records.append(dict(path=name, expected=expected, observed=observed, state=state))
    tsc = ROOT / "plugin-overlay/node_modules/typescript/bin/tsc"
    steps = [
        ("python", [sys.executable, "-m", "unittest", "-v", "test_lifecycle",
                    "test_completion", "test_gateway", "test_process",
                    "test_profile_environment", "test_plugin_catalogue"]),
        ("sdk-build", [args.node, str(tsc), "--project", "plugin-overlay/tsconfig.json",
                       "--outDir", str(args.output / "sdk-build")]),
        ("transport-build", [args.node, str(tsc), "--target", "ES2022", "--module",
                             "commonjs", "--lib", "ES2022,DOM", "--strict",
                             "--esModuleInterop", "--skipLibCheck", "--outDir",
                             "plugin-tests/build", "plugin-overlay/src/runtime.ts",
                             "plugin-overlay/src/catalogue.ts"]),
        ("node", [args.node, "--test", "plugin-tests/catalogue.test.cjs",
                  "plugin-tests/runtime.test.cjs"]),
    ]
    results = {}
    for name, command in steps:
        completed = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, encoding="utf-8",
                                   errors="replace", check=False)
        log = args.output / (name + ".log")
        log.write_text(completed.stdout, encoding="utf-8", newline="\n")
        results[name] = dict(exit_code=completed.returncode, log_sha256=digest(log))
        print(f"{name}: exit={completed.returncode}")
        print(completed.stdout)
    # Recheck generated standalone outputs against the archive, not SDK acceptance.
    generated = {
        name: digest(ROOT / name)
        for name in ("plugin-tests/build/catalogue.js", "plugin-tests/build/runtime.js")
        if (ROOT / name).is_file()
    }
    dependencies = {
        "lock_sha256": digest(ROOT / "plugin-overlay/package-lock.json"),
        "packages": {
            name: json.loads((ROOT / "plugin-overlay/node_modules" / name /
                              "package.json").read_text(encoding="utf-8"))["version"]
            for name in ("@lmstudio/sdk", "typescript", "zod", "@types/node")
        },
    }
    sdk_outputs = {
        path.name: digest(path)
        for path in sorted((args.output / "sdk-build").glob("*.js"))
    }
    receipt = dict(scope="R12 recovered subset; NOT host acceptance",
                   python=platform.python_version(), platform=platform.system(),
                   node=subprocess.check_output([args.node, "--version"], text=True).strip(),
                   manifest_sha256=digest(manifest), archive_members=records,
                   generated=generated, steps=results, dependencies=dependencies,
                   sdk_outputs=sdk_outputs)
    (args.output / "receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    return int(any(item["state"] == "MISMATCH" for item in records)
               or any(item["exit_code"] for item in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
