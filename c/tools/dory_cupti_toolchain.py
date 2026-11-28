#!/usr/bin/env python3
"""Fetch a checksum-pinned official CUPTI SDK into a private, temporary tree.

No installation, licence acceptance, registry or global PATH changes. NVIDIA
CUDA Toolkit licence: https://docs.nvidia.com/cuda/eula/index.html
"""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import urllib.request
import zipfile

URL = ("https://developer.download.nvidia.com/compute/cuda/redist/cuda_cupti/"
       "windows-x86_64/cuda_cupti-windows-x86_64-13.2.23-archive.zip")
SHA256 = "3807239e0e19e096decb66a04d6e55f4ecf3b6641f874f891c40a5cd6b1aada3"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "cupti-13.2.23.zip"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise RuntimeError("CUPTI checksum mismatch")
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if member.is_dir():
                continue
            parts = PurePosixPath(member.filename).parts
            if len(parts) < 2 or ".." in parts or PurePosixPath(member.filename).is_absolute():
                raise ValueError("unsafe CUPTI archive member")
            target = root / "sdk" / Path(*parts[1:])
            if not target.resolve().is_relative_to(root):
                raise ValueError("CUPTI archive path escaped output")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(member))
    print(f"CUPTI 13.2.23 archive SHA-256 verified: {SHA256}")
    print(f"Private SDK: {root / 'sdk'}")

if __name__ == "__main__":
    main()
