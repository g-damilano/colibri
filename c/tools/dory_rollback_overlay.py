#!/usr/bin/env python3
"""Validate or restore a private Dory overlay backup, never deleting weights.

Dry run by default. Close Colibri and stop its API before using --apply.
Refuses to overwrite files changed after deployment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import socket


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    base = json.loads((args.backup / "integration-manifest.json").read_text(encoding="utf-8-sig"))
    root = Path(base["installation"]).resolve()
    manifest = json.loads((args.backup / "dory-overlay.json").read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        path = Path(entry["path"]).resolve()
        rel = path.relative_to(root)
        if not path.is_file() or sha(path) != entry["after"]:
            raise RuntimeError(f"Changed since deployment, refusing overwrite: {path}")
        if entry["existed"]:
            saved = args.backup / "installation" / rel
            if sha(saved) != entry["before"]:
                raise RuntimeError(f"Backup failed validation: {saved}")
    allowed = {"config.json", "gguf.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"}
    for name in manifest["registrations"]:
        directory = Path(name)
        if directory.name not in {f"dory-4b-q5-k-m-loops{n}" for n in range(1, 5)}:
            raise RuntimeError("Unexpected registration name")
        if any(p.name not in allowed or not p.is_file() for p in directory.iterdir()):
            raise RuntimeError(f"Registration contains new user files, refusing removal: {directory}")
    print(f"Validated {len(manifest['files'])} deployed files and four metadata-only registrations.")
    if not args.apply:
        print("Dry run only. Close Colibri, stop its API, then repeat with --apply.")
        return
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", args.port)) == 0:
            raise RuntimeError("Stop the existing Colibri API before rollback")
    for entry in manifest["files"]:
        path = Path(entry["path"]).resolve()
        if entry["existed"]:
            shutil.copy2(args.backup / "installation" / path.relative_to(root), path)
        else:
            path.unlink()
    for name in manifest["registrations"]:
        directory = Path(name)
        for path in directory.iterdir():
            path.unlink()
        directory.rmdir()
    print("Original installation restored; no checkpoint/model weights were touched.")
    print("OpenCode's additive provider and the optional desktop shortcut can be removed separately.")


if __name__ == "__main__":
    main()
