#!/usr/bin/env python3
"""Read-only scan of every new Git blob in a publication history range.

This is a heuristic audit, not a guarantee of secret detection. Never prints
matched values. Inherited upstream history is outside the reported range.
"""
import argparse
import json
import re
import subprocess


def git(*args):
    return subprocess.check_output(["git", *args])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="e479104ae01bdc40ce81e675299b1d230891b321")
    parser.add_argument("--head", default="HEAD")
    args = parser.parse_args()
    patterns = {
        "github_token": rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b",
        "private_key": rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
        "aws_access_key": rb"\bAKIA[0-9A-Z]{16}\b",
        "openai_key": rb"\bsk-(?:proj-)?[A-Za-z0-9_-]{40,}\b",
    }
    findings, count, total = [], 0, 0
    for line in git("rev-list", "--objects", f"{args.base}..{args.head}").splitlines():
        oid, _, path = line.partition(b" ")
        if git("cat-file", "-t", oid.decode()).strip() != b"blob":
            continue
        data = git("cat-file", "blob", oid.decode())
        count += 1
        total += len(data)
        name = path.decode("utf-8", errors="replace")
        reasons = [label for label, pattern in patterns.items() if re.search(pattern, data)]
        if b"\0" in data:
            reasons.append("binary_blob")
        if len(data) > 5 * 1024 * 1024:
            reasons.append("oversize_blob")
        if re.search(r"\.(?:gguf|safetensors|exe|dll|zip|log|f32|bin)$", name, re.I):
            reasons.append("excluded_artifact_extension")
        if reasons:
            findings.append({"blob": oid.decode(), "path": name, "reasons": reasons})
    result = {"passed": not findings, "base": git("rev-parse", args.base).decode().strip(),
              "head": git("rev-parse", args.head).decode().strip(),
              "new_blob_count": count, "new_blob_bytes": total,
              "findings": findings, "scope": "new reachable blobs only; heuristic plus human review"}
    print(json.dumps(result, indent=2))
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
