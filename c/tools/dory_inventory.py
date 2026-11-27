#!/usr/bin/env python3
"""Record the actual Dory GGUF header, tensor index and source identities."""
import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

from gguf_reader import GGUFReader


def revision(path):
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(path), *args], text=True).strip()
    return {"path": str(path.resolve()), "revision": git("rev-parse", "HEAD"),
            "status": git("status", "--short"),
            "origin": git("remote", "get-url", "origin")}


def inventory(model, reference):
    with GGUFReader(str(model)) as reader:
        metadata = dict(reader.metadata)
        # Tokenizer arrays are large; retain their identities without duplicating them.
        for key, value in list(metadata.items()):
            if key.startswith("tokenizer.") and isinstance(value, list):
                encoded = json.dumps(value, ensure_ascii=False,
                                     separators=(",", ":")).encode()
                metadata[key] = {"count": len(value),
                                 "json_sha256": hashlib.sha256(encoded).hexdigest()}
        tensors = reader.tensors
        size = reader.file_size
    with model.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    return {
        "checkpoint": {"path": str(model.resolve()), "bytes": size,
                       "sha256": checksum},
        "colibri": revision(Path(__file__).resolve().parents[2]),
        "reference": revision(reference),
        "host": {"platform": platform.platform(), "python": platform.python_version()},
        "metadata": metadata, "tensors": tensors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = inventory(args.model, args.reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("checkpoint", "colibri", "reference")},
                     indent=2))
    print(f"{len(result['tensors'])} tensors recorded in {args.out}")


if __name__ == "__main__":
    main()
