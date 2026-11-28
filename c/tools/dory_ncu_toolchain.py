#!/usr/bin/env python3
"""Unpack checksum-pinned official Nsight Compute privately; no installer.

Manifest: NVIDIA CUDA redist 13.2.0. NVIDIA SLA/EULA applies to the archive;
no package or vendor source is redistributed by this repository.
"""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import urllib.request
import zipfile

URL=("https://developer.download.nvidia.com/compute/cuda/redist/nsight_compute/"
     "windows-x86_64/nsight_compute-windows-x86_64-2026.1.0.9-archive.zip")
SHA256="0759b2b7f8837dc7e76e5700bbd9a8340e575bc174ee15afa7787549c16ba3ef"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args();root=args.out.resolve();root.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(root).free<3*1024**3:raise RuntimeError("need 3 GiB free temporary disk space")
    archive=root/"nsight-compute-2026.1.0.9.zip"
    if not archive.exists():
        part=archive.with_suffix(".part")
        with urllib.request.urlopen(URL,timeout=120) as src,part.open("wb") as dst:
            shutil.copyfileobj(src,dst)
        part.replace(archive)
    with archive.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA256:raise RuntimeError("Nsight Compute checksum mismatch")
    with zipfile.ZipFile(archive) as z:
        for m in z.infolist():
            if m.is_dir():continue
            parts=PurePosixPath(m.filename).parts
            if len(parts)<2 or ".." in parts or PurePosixPath(m.filename).is_absolute():
                raise ValueError("unsafe profiler archive member")
            path=root/"sdk"/Path(*parts[1:])
            if not path.resolve().is_relative_to(root):raise ValueError("profiler member escaped output")
            path.parent.mkdir(parents=True,exist_ok=True)
            with z.open(m) as src,path.open("wb") as dst:shutil.copyfileobj(src,dst)
    print("Nsight Compute 2026.1.0.9 archive SHA-256 verified: "+SHA256)
    for path in (root/"sdk").rglob("ncu.exe"):print(path)

if __name__=="__main__":
    main()
