#!/usr/bin/env python3
"""Assemble only the missing Microsoft C++ compiler in a private build folder.

Uses Microsoft's VS 2022 channel and payload SHA-256 checks, reusing an
existing Windows SDK. Does not run installers, change PATH/registry, or delete
files. Downloaded Microsoft components retain their own licence; this utility
does not grant or accept licence terms. Review the manifest's licence URL and
use only under an applicable Visual Studio/Build Tools licence.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import urllib.request
import zipfile

CHANNEL = "https://aka.ms/vs/17/release/channel"


def fetch(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--series", default="14.44")
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--download", action="store_true",
                        help="Download compiler files under your applicable Microsoft licence")
    args = parser.parse_args()
    root = args.out.resolve()
    channel = json.loads(fetch(CHANNEL))
    channel_item = next(x for x in channel["channelItems"]
                        if x["id"] == "Microsoft.VisualStudio.Manifests.VisualStudio")
    manifest_url = channel_item["payloads"][0]["url"]
    raw = fetch(manifest_url)
    manifest = json.loads(raw)
    packages = {}
    for package in manifest["packages"]:
        packages.setdefault(package["id"].lower(), []).append(package)
    suffix = ".tools.hostx64.targetx64.base"
    candidates = [key for key in packages if key.startswith(f"microsoft.vc.{args.series}.")
                  and key.endswith(suffix) and ".premium." not in key]
    if not candidates:
        raise RuntimeError(f"MSVC series {args.series} absent from official channel")
    tool = sorted(candidates)[-1]
    family = tool.removesuffix(suffix)
    ids = [tool, family + ".tools.hostx64.targetx64.res.base",
           family + ".crt.headers.base", family + ".crt.x64.desktop.base",
           family + ".crt.x64.store.base"]
    product = next(x for x in channel["channelItems"] if x["id"] == "Microsoft.VisualStudio.Product.BuildTools")
    resource = next(x for x in product["localizedResources"] if x["language"] == "en-us")
    sdks = [x.name for x in (args.sdk / "Include").iterdir()
            if (x / "ucrt/stdio.h").is_file()
            and (args.sdk / "Lib" / x.name / "um/x64/kernel32.lib").is_file()]
    sdk_version = max(sdks, key=lambda x: tuple(map(int, x.split("."))))
    record = {"channel": CHANNEL, "manifest_url": manifest_url,
              "manifest_sha256": hashlib.sha256(raw).hexdigest(),
              "licence": resource["license"], "tool_family": family,
              "existing_sdk_version": sdk_version, "system_install": False, "payloads": []}
    for package_id in ids:
        package = next(x for x in packages[package_id] if x.get("language") in (None, "en-US"))
        for payload in package["payloads"]:
            record["payloads"].append({"package": package["id"], "url": payload["url"],
                                       "sha256": payload["sha256"], "filename": payload["fileName"]})
    print(json.dumps(record, indent=2), flush=True)
    if not args.download:
        return
    root.mkdir(parents=True, exist_ok=True)
    archives = root / "archives"
    archives.mkdir(exist_ok=True)
    for payload in record["payloads"]:
        name = Path(payload["filename"]).name
        archive = archives / name
        if not archive.exists():
            archive.write_bytes(fetch(payload["url"]))
        if hashlib.sha256(archive.read_bytes()).hexdigest().lower() != payload["sha256"].lower():
            raise RuntimeError(f"Payload checksum mismatch: {name}")
        with zipfile.ZipFile(archive) as package:
            for member in package.infolist():
                parts = PurePosixPath(member.filename).parts
                if member.is_dir() or not parts or parts[0] != "Contents":
                    continue
                relative = Path(*parts[1:])
                target = (root / relative).resolve()
                if not target.is_relative_to(root) or ".." in parts:
                    raise RuntimeError("Unsafe archive member")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(package.read(member))
        print("Verified compiler package:", payload["package"], flush=True)
    versions = list((root / "VC/Tools/MSVC").iterdir())
    if len(versions) != 1:
        raise RuntimeError("Expected one private compiler version")
    compiler = versions[0]
    sdk = args.sdk.resolve()
    includes = [compiler / "include"] + [sdk / "Include" / sdk_version / x for x in ("ucrt", "shared", "um", "winrt")]
    libs = [compiler / "lib/x64"] + [sdk / "Lib" / sdk_version / x / "x64" for x in ("ucrt", "um")]
    record["compiler_version"] = compiler.name
    (root / "setup_x64.cmd").write_text(
        "@echo off\n"
        f'set "PATH={compiler / "bin/Hostx64/x64"};{sdk / "bin" / sdk_version / "x64"};%PATH%"\n'
        f'set "INCLUDE={";".join(map(str, includes))}"\n'
        f'set "LIB={";".join(map(str, libs))}"\n'
        'set "VSCMD_ARG_HOST_ARCH=x64"\nset "VSCMD_ARG_TGT_ARCH=x64"\n'
        f'set "VCToolsVersion={compiler.name}"\nset "VCToolsInstallDir={compiler}\\"\n',
        encoding="utf-8")
    # NVCC probes this traditional layout even with --use-local-env. These
    # are functional adapters to the real portable compiler/SDK environment,
    # not empty files or an unsupported-compiler version bypass.
    adapters = root / "VC/Auxiliary/Build"
    adapters.mkdir(parents=True, exist_ok=True)
    for name in ("vcvarsall.bat", "vcvars64.bat"):
        (adapters / name).write_text(
            '@echo off\ncall "%~dp0..\\..\\..\\setup_x64.cmd"\nexit /b %ERRORLEVEL%\n',
            encoding="utf-8")
    record["nvcc_layout_adapter"] = "functional vcvars*.bat forwarding to private x64 setup"
    (root / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("Portable compiler assembled; existing SDK reused. No system configuration changed.", flush=True)


if __name__ == "__main__":
    main()
