#!/usr/bin/env python3
"""Start the existing Colibri API temporarily and exercise real Dory HTTP output."""
import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, CTX="128", DORY_LOOPS="1", GQ_EXACT="1",
               COLI_CUDA="1" if args.cuda else "0", PYTHONUTF8="1")
    # Avoid the Windows venv redirector PID: wait for the real server process.
    command = [getattr(sys, "_base_executable", sys.executable),
               str(Path(__file__).resolve().parents[1] / "openai_server.py"),
               "--engine", str(args.engine.resolve()), "--model", str(args.model.resolve()),
               "--host", "127.0.0.1", "--port", str(port)]
    with tempfile.TemporaryDirectory(prefix="dory-api-") as tmp:
        logpath = Path(tmp) / "gateway.log"
        with logpath.open("wb") as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=log)
            try:
                deadline = time.monotonic() + 90
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(logpath.read_text(encoding="utf-8", errors="replace"))
                    try:
                        with urllib.request.urlopen(url + "/health", timeout=1) as r:
                            health = json.load(r)
                        break
                    except (urllib.error.URLError, TimeoutError):
                        if time.monotonic() >= deadline:
                            raise RuntimeError("API readiness timeout")
                        time.sleep(.1)

                def post(path, body):
                    req = urllib.request.Request(url + path, json.dumps(body).encode(),
                                                 {"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=120) as response:
                        return response.read().decode()

                with urllib.request.urlopen(url + "/v1/models", timeout=10) as response:
                    models = json.load(response)
                model_id = models["data"][0]["id"]
                body = {"model": model_id, "messages": [{"role": "user", "content": "Say hello."}],
                        "max_tokens": 4, "temperature": 0, "top_p": 1,
                        "enable_thinking": False}
                plain = json.loads(post("/v1/chat/completions", body))
                sse = post("/v1/chat/completions", dict(body, stream=True))
                chunks = [json.loads(line[6:]) for line in sse.splitlines()
                          if line.startswith("data: ") and line != "data: [DONE]"]
                streamed = "".join(c["choices"][0].get("delta", {}).get("content") or ""
                                   for c in chunks if c.get("choices"))
                assert "data: [DONE]" in sse
                text = plain["choices"][0]["message"].get("content")
                assert text and streamed == text, (plain, sse)
                assert plain["usage"]["prompt_tokens"] > 0
                replay = json.loads(post("/v1/chat/completions", body))
                assert replay["choices"][0]["message"]["content"] == text
                stopped = json.loads(post("/v1/chat/completions", dict(body, stop=["!"])))
                assert stopped["choices"][0]["message"]["content"] == "Hello"
                assert stopped["choices"][0]["finish_reason"] == "stop"
                completion = json.loads(post("/v1/completions", {
                    "model": model_id, "prompt": "The capital of France is",
                    "max_tokens": 4, "temperature": 0, "top_p": 1}))
                assert completion["choices"][0]["text"].startswith(" Paris")
                try:
                    post("/v1/chat/completions", dict(body, tools=[{
                        "type": "function", "function": {"name": "get_weather",
                        "parameters": {"type": "object", "properties": {}}}}]))
                    raise AssertionError("unqualified tool request was accepted")
                except urllib.error.HTTPError as error:
                    assert error.code == 400
                    tool_error = json.load(error)
                record = {"passed": True, "cuda": args.cuda, "health": health,
                          "models": models, "non_streaming": plain,
                          "streamed_text": streamed, "sse_chunks": len(chunks),
                          "request_replay_exact": True, "stop_sequence": stopped,
                          "completion": completion, "unqualified_tools_rejected": tool_error}
                args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                print(json.dumps(record, indent=2))
            finally:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait(timeout=10)
                args.out.with_suffix(".log").write_bytes(logpath.read_bytes())
        # Kill-on-close jobs release inherited engine log handles asynchronously.
        deadline = time.monotonic() + 10
        while True:
            try:
                logpath.unlink()
                break
            except PermissionError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.05)


if __name__ == "__main__":
    main()
