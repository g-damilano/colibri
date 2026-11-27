#!/usr/bin/env python3
"""Real OpenCode V2 CLI → native Colibri → Dory → read tool qualification.

Uses a private server and isolated home/config/data directories. Raw CLI and
gateway logs stay outside Git; the published result contains only synthetic
probe outcomes, versions and hashes. Never edits the user's active config.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openai_server import _win_kill_on_close_job


def close_job(handle):
    if handle and sys.platform == "win32":
        from ctypes import wintypes
        close = ctypes.WinDLL("kernel32").CloseHandle
        close.argtypes = [wintypes.HANDLE]
        close.restype = wintypes.BOOL
        close(handle)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cli", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--loops", type=int, choices=range(1, 5), default=1)
    args = p.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=False)
    root = args.scratch.resolve()
    project = root / "project"
    project.mkdir()
    nonce = "DORY-CLIENT-PROBE-" + uuid.uuid4().hex
    (project / "input.txt").write_text(nonce + "\n", encoding="utf-8")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    model_ref = "dory-local/dory-colibri"
    config = {
        "$schema": "https://opencode.ai/config.json",
        "model": model_ref, "default_agent": "dory-probe", "snapshots": False,
        "compaction": {"auto": False},
        "policies": [{"action": "provider.use", "resource": "*", "effect": "deny"},
                     {"action": "provider.use", "resource": "dory-local", "effect": "allow"}],
        "providers": {"dory-local": {
            "name": "Native Colibri Dory probe",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {"baseURL": endpoint + "/v1", "headerTimeout": 1200000,
                         "chunkTimeout": 1200000},
            "body": {"enable_thinking": False, "temperature": 0, "max_tokens": 128},
            "compatibility": {"maxTokensField": "max_tokens"},
            "models": {"dory-colibri": {"capabilities": {
                "tools": True, "input": ["text"], "output": ["text"]},
                "limit": {"context": 8192, "output": 128}}}}},
        "agents": {"dory-probe": {"mode": "primary", "steps": 3,
            "system": "Read input.txt using the read tool. Return its entire contents verbatim. Do not guess.",
            "permissions": [{"action": "*", "resource": "*", "effect": "deny"},
                            {"action": "read", "resource": "*", "effect": "allow"}]}}
    }
    (project / "opencode.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    keep = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC", "PATHEXT",
            "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA"}
    clean = {k: v for k, v in os.environ.items() if k.upper() in keep}
    client_env = dict(clean, HOME=str(root / "home"), USERPROFILE=str(root / "home"),
                      XDG_CONFIG_HOME=str(root / "config"), XDG_DATA_HOME=str(root / "data"),
                      XDG_CACHE_HOME=str(root / "cache"), XDG_STATE_HOME=str(root / "state"),
                      OPENCODE_DISABLE_FREE_MODELS="1")
    server_env = dict(clean, CTX="8192", DORY_LOOPS=str(args.loops), GQ_EXACT="1",
                      COLI_CUDA="1", PYTHONUTF8="1")
    record = {"passed": False, "scope": "real OpenCode V2, restricted read-only primary agent",
              "loops": args.loops, "context": 8192, "source_commit": subprocess.check_output(
                  ["git", "rev-parse", "HEAD"], text=True).strip(),
              "engine_sha256": hashlib.sha256(args.engine.read_bytes()).hexdigest()}
    jobs, processes = [], []
    version = subprocess.run([str(args.cli), "--version"], capture_output=True, text=True,
                             timeout=20, check=True)
    record["client_version"] = version.stdout.strip()
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    try:
        with (root / "gateway.log").open("wb") as gateway_log:
            server = subprocess.Popen([
                getattr(sys, "_base_executable", sys.executable),
                str(Path(__file__).resolve().parents[1] / "openai_server.py"),
                "--model", str(args.model.resolve()), "--engine", str(args.engine.resolve()),
                "--host", "127.0.0.1", "--port", str(port)],
                env=server_env, stdout=gateway_log, stderr=gateway_log, creationflags=flags)
            processes.append(server)
            jobs.append(_win_kill_on_close_job(server.pid))
            deadline = time.monotonic() + 120
            while True:
                if server.poll() is not None:
                    raise RuntimeError("gateway exited before readiness")
                try:
                    with urllib.request.urlopen(endpoint + "/health", timeout=2) as response:
                        health = json.load(response)
                    if health.get("arch") != "dory":
                        raise RuntimeError("wrong engine family")
                    break
                except (urllib.error.URLError, TimeoutError):
                    if time.monotonic() >= deadline:
                        raise RuntimeError("gateway readiness timeout")
                    time.sleep(.1)
            command = [str(args.cli), "run", "--standalone", "--archived",
                       "--model", model_ref, "--agent", "dory-probe", "--format", "json",
                       "Read input.txt with the read tool and return the file's contents exactly."]
            start = time.monotonic()
            with (root / "client.jsonl").open("wb") as output, (root / "client.stderr").open("wb") as errors:
                client = subprocess.Popen(command, cwd=project, env=client_env,
                                          stdout=output, stderr=errors, creationflags=flags)
                processes.append(client)
                jobs.append(_win_kill_on_close_job(client.pid))
                client.wait(timeout=args.timeout)
            record.update(client_exit=client.returncode, seconds=time.monotonic() - start)
            if client.returncode:
                raise RuntimeError("client exited nonzero; inspect private client logs")
            events = []
            for line in (root / "client.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    events.append(json.loads(line))
                except ValueError:
                    continue
            tools = [e.get("part", {}) for e in events if e.get("type") == "tool_use"]
            texts = [e.get("part", {}).get("text", "") for e in events if e.get("type") == "text"]
            record.update(event_types=sorted({e.get("type", "") for e in events}),
                          tool_names=[t.get("tool") for t in tools],
                          final_contains_fixture=nonce in "".join(texts))
            if not any(t.get("tool") == "read" for t in tools) or not record["final_contains_fixture"]:
                raise RuntimeError("real read-tool event and final unseen fixture contents not both verified")
            record["passed"] = True
    except Exception as error:
        record["failure"] = str(error)
        raise
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
        for job in reversed(jobs):
            close_job(job)
        args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
