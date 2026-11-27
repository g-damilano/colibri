#!/usr/bin/env python3
"""Apply a Dory-only source/runtime overlay to an already backed-up installation.

No model weights are copied. Existing engines, API settings, authentication and
model registrations are not replaced. The private manifest records every file.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", type=Path, required=True)
    parser.add_argument("--backup", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--cuda-engine", type=Path, required=True)
    parser.add_argument("--cpu-engine", type=Path, required=True)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[2]
    if not (args.backup / "integration-manifest.json").is_file():
        raise RuntimeError("Complete the installation/configuration backup first")
    files = [
        "c/coli", "c/family_registry.py", "c/openai_server.py", "c/setup_flow.py",
        "c/tools/gguf_import.py", "c/tools/dory_schema.py", "ui/models.py", "ui/server.py", "ui/index.html",
    ]
    operations = [(source / name, args.install / name) for name in files]
    if (args.install / "c/ui/models.py").exists():
        operations.append((source / "ui/models.py", args.install / "c/ui/models.py"))
        operations.append((source / "ui/server.py", args.install / "c/ui/server.py"))
        operations.append((source / "ui/index.html", args.install / "c/ui/index.html"))
    operations += [
        (args.cuda_engine, args.install / "c/dory.exe"),
        (args.cpu_engine, args.install / "c/dory-cpu.exe"),
    ]
    for name in ("coli_cuda.dll", "cudart64_12.dll"):
        existing = args.install / "c" / name
        qualified = args.cuda_engine.parent / name
        if existing.exists() and sha(existing) != sha(qualified):
            raise RuntimeError(f"Installed {name} differs from the qualified runtime; investigate first")
        if not existing.exists():
            operations.append((qualified, existing))
    manifest = {"source_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source, text=True).strip(),
        "files": [], "registrations": [], "weights_copied": False}
    # Refuse to overwrite any private changes since the backup.
    for origin, dest in operations:
        rel = dest.relative_to(args.install)
        saved = args.backup / "installation" / rel
        if dest.exists() and (not saved.exists() or sha(saved) != sha(dest)):
            raise RuntimeError(f"Installation changed since backup: {rel}")
        if not origin.is_file():
            raise FileNotFoundError(origin)
    for origin, dest in operations:
        existed = dest.exists()
        before = sha(dest) if existed else None
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, dest)
        if sha(origin) != sha(dest):
            raise RuntimeError(f"Copy verification failed: {dest}")
        manifest["files"].append({"path": str(dest), "existed": existed,
                                  "before": before, "after": sha(dest)})
        (args.backup / "dory-overlay.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for loops in range(1, 5):
        dest = args.models / f"dory-4b-q5-k-m-loops{loops}"
        dest.mkdir(exist_ok=False)
        manifest["registrations"].append(str(dest))
        for name in ("config.json", "gguf.json", "tokenizer.json", "tokenizer_config.json",
                     "generation_config.json"):
            shutil.copy2(args.registration / name, dest / name)
        config = json.loads((dest / "config.json").read_text(encoding="utf-8"))
        config["colibri_dory"] = {"loops": loops}
        config["colibri_gguf"]["name"] = f"NVIDIA Nemotron-Labs Dory 1.0 4B Q5_K_M (loops {loops})"
        (dest / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        (args.backup / "dory-overlay.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"files_verified": len(manifest["files"]), "profiles": 4,
                      "weights_copied": False, "manifest": str(args.backup / "dory-overlay.json")}))


if __name__ == "__main__":
    main()
