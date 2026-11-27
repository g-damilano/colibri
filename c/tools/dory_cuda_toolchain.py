#!/usr/bin/env python3
"""Assemble a pinned, temporary Windows CUDA toolkit without an installer."""
import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
COMPONENTS = {
    "cuda_nvcc": ("13.2.86", "3e9b024c9a3199689721b4a02bf7337aaea7bedc5ddd42a08ed34d9c81fe1e3e"),
    "cuda_crt": ("13.2.86", "a8d61bacb23bbc7131b9ccff0876abec3edb68f3b767bfb0377e5571892e9c19"),
    "cuda_cudart": ("13.2.86", "024e0c1055343d9d2a7d35c90fb7695db14cc2f05bb962198eb18b92c73b32be"),
    "cuda_cccl": ("13.2.86", "f8d75fba1f3b597ae625283fe3a03928f09223be75941a69c497e2b412b752be"),
    "libnvvm": ("13.2.86", "293de78978866080e7d8b43d316a27c45a51eda1ffccd1bd01b6b624d5f88779"),
    "libcublas": ("13.4.1.3", "bc6f590490134f4dbe29672b72e536c44362cc5f738a0f7e48c8c3c141e9b24a"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 8 * 1024**3:
        raise RuntimeError("need at least 8 GiB free for temporary CUDA tools")
    archives, cuda = root / "archives", root / "cuda"
    archives.mkdir(exist_ok=True)
    cuda.mkdir(exist_ok=True)
    manifest = []
    for name, (version, checksum) in COMPONENTS.items():
        filename = f"{name}-windows-x86_64-{version}-archive.zip"
        url = BASE + f"{name}/windows-x86_64/{filename}"
        archive = archives / filename
        if not archive.exists():
            print(f"Downloading {name} {version}", flush=True)
            partial = archive.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=120) as source, partial.open("wb") as out:
                shutil.copyfileobj(source, out)
            partial.replace(archive)
        if digest(archive) != checksum:
            raise RuntimeError(f"checksum mismatch: {archive}")
        with zipfile.ZipFile(archive) as package:
            for entry in package.infolist():
                if entry.is_dir():
                    continue
                parts = PurePosixPath(entry.filename).parts
                if len(parts) < 2 or ".." in parts or PurePosixPath(entry.filename).is_absolute():
                    raise RuntimeError(f"unexpected archive member: {entry.filename}")
                relative = Path(*parts[1:])
                if relative.name.lower().startswith(("license", "version", "eula")):
                    relative = Path("licenses") / name / relative.name
                target = cuda / relative
                if not target.resolve().is_relative_to(cuda.resolve()):
                    raise RuntimeError("archive member escapes toolkit directory")
                target.parent.mkdir(parents=True, exist_ok=True)
                with package.open(entry) as source, target.open("wb") as out:
                    shutil.copyfileobj(source, out)
        manifest.append({"component": name, "version": version, "url": url,
                         "sha256": checksum, "archive_bytes": archive.stat().st_size})
        print(f"Verified and extracted {name}", flush=True)
    record = {"release": "13.2.2", "toolkit": str(cuda), "components": manifest,
              "system_install": False, "driver_modified": False}
    (root / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Temporary CUDA toolkit: {cuda}")


if __name__ == "__main__":
    main()
