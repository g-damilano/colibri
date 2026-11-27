#!/usr/bin/env python3
"""Verify a link-mode import against the recorded original Dory checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

from dory_schema import dory_config
from gguf_reader import GGUFReader


def verify(folder, inventory):
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    link = json.loads((folder / "gguf.json").read_text(encoding="utf-8"))
    original = inventory["checkpoint"]
    source = Path(original["path"])
    if (link.get("arch") != "dory" or link.get("mode") != "link" or
            link.get("format") != "colibri-gguf-v1" or
            not Path(link["gguf"]).is_absolute() or
            Path(link["gguf"]).resolve() != source.resolve()):
        raise ValueError("import does not link the original Dory GGUF")
    if any(folder.rglob("*.gguf")):
        raise ValueError("import directory contains copied GGUF weights")
    if source.stat().st_size != original["bytes"] or link["size"] != original["bytes"]:
        raise ValueError("source size changed")
    with source.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != original["sha256"]:
        raise ValueError("source checksum changed")
    with GGUFReader(str(source)) as reader:
        expected, _ = dory_config(reader.metadata,
                                  {t["name"]: t for t in reader.tensors})
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"imported config disagrees with GGUF: {key}")
    for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        json.loads((folder / name).read_text(encoding="utf-8"))
    return {"passed": True, "mode": "link", "source_sha256": checksum,
            "tensor_count": len(inventory["tensors"]),
            "model_type": cfg["model_type"], "copied_weight_bytes": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.folder, json.loads(args.inventory.read_text(encoding="utf-8")))
    text = json.dumps(result, indent=2)
    args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
