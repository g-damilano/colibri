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
    p.add_argument("--resident", action="store_true")
    p.add_argument("--batch",type=int,default=1)
    p.add_argument("--prefix-reuse", action="store_true")
    p.add_argument("--cache", choices=("per_loop", "last_loop"), default="per_loop")
    p.add_argument("--loops", type=int, choices=range(1,5), default=1)
    p.add_argument("--qualify-tools", action="store_true")
    args = p.parse_args()
    if args.resident and not args.cuda:
        p.error("--resident requires --cuda")
    if not 1<=args.batch<=128 or (args.batch>1 and not args.resident):
        p.error("--batch requires 1..128 and resident CUDA for values >1")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, CTX="128", DORY_LOOPS=str(args.loops), GQ_EXACT="1",
               COLI_CUDA="1" if args.cuda else "0", PYTHONUTF8="1",
               DORY_CUDA_RESIDENT="1" if args.resident else "0",DORY_PREFILL_BATCH=str(args.batch),
               DORY_KV_CACHE=args.cache,DORY_PREFIX_REUSE="1" if args.prefix_reuse else "0")
    if args.qualify_tools:
        env.update(CTX="2048", DORY_LOOPS="4")
    # Avoid the Windows venv redirector PID: wait for the real server process.
    command = [getattr(sys, "_base_executable", sys.executable),
               str(Path(__file__).resolve().parents[1] / "openai_server.py"),
               "--engine", str(args.engine.resolve()), "--model", str(args.model.resolve()),
               "--host", "127.0.0.1", "--port", str(port)]
    with tempfile.TemporaryDirectory(prefix="dory-api-") as tmp:
        logpath = Path(tmp) / "gateway.log"
        record = {"passed": False}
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

                timings = []

                def post(path, body):
                    req = urllib.request.Request(url + path, json.dumps(body).encode(),
                                                 {"Content-Type": "application/json"})
                    start = time.monotonic()
                    with urllib.request.urlopen(req, timeout=600 if args.qualify_tools else 120) as response:
                        text = response.read().decode()
                    elapsed = time.monotonic() - start
                    timings.append({"path": path, "seconds": elapsed, "stream": bool(body.get("stream"))})
                    print(f"{path} stream={bool(body.get('stream'))} {elapsed:.2f}s", flush=True)
                    return text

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
                record = {"passed": not args.qualify_tools, "cuda": args.cuda, "health": health,
                          "resident": args.resident, "loops": 4 if args.qualify_tools else args.loops,
                          "prefix_reuse_requested":args.prefix_reuse,"cache":args.cache,
                          "prefill_batch_capacity":args.batch,
                          "requested_exact_float_rows":os.environ.get("COLI_CUDA_BD_FLOAT_NR","4"),
                          "requested_exact_float_input":os.environ.get("COLI_CUDA_BD_FLOAT_X","shared"),
                          "models": models, "non_streaming": plain,
                          "streamed_text": streamed, "sse_chunks": len(chunks),
                          "request_replay_exact": True, "stop_sequence": stopped,
                          "completion": completion, "request_timings": timings}
                if args.qualify_tools:
                    from dory_tool_model_accept import TOOLS, execute_stub
                    messages = [{"role": "user", "content":
                        "Use get_inventory to look up the inventory for widget. Then use multiply "
                        "to multiply that count by 6. Report the resulting number. Do not guess "
                        "inventory or arithmetic results; use both tools."}]
                    initial = list(messages)
                    turns, executed = [], []
                    record["tool_qualification"] = {"passed": False, "loops": 4,
                                                   "turns": turns, "executed": executed}
                    for _ in range(4):
                        reply = json.loads(post("/v1/chat/completions", dict(body,
                            messages=messages, tools=TOOLS, tool_choice="auto", max_tokens=128)))
                        turns.append(reply)
                        args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                        message = reply["choices"][0]["message"]
                        calls = message.get("tool_calls") or []
                        if not calls:
                            assert executed == ["get_inventory", "multiply"]
                            assert "42" in message["content"]
                            break
                        assert reply["choices"][0]["finish_reason"] == "tool_calls"
                        messages.append(message)
                        for call in calls:
                            fn = call["function"]
                            result = execute_stub(fn["name"], json.loads(fn["arguments"]), executed)
                            messages.append({"role": "tool", "tool_call_id": call["id"],
                                             "content": json.dumps(result)})
                    else:
                        raise AssertionError("autonomous HTTP tool task did not finish")
                    tool_sse = post("/v1/chat/completions", dict(body, messages=initial,
                                    tools=TOOLS, tool_choice="auto", max_tokens=128, stream=True))
                    events = [json.loads(line[6:]) for line in tool_sse.splitlines()
                              if line.startswith("data: ") and line != "data: [DONE]"]
                    function = {"name": "", "arguments": ""}
                    finish = None
                    leaked = ""
                    for event in events:
                        assert "error" not in event
                        for choice in event.get("choices", []):
                            finish = choice.get("finish_reason") or finish
                            delta = choice.get("delta", {})
                            leaked += delta.get("content") or ""
                            for call in delta.get("tool_calls") or []:
                                assert call["index"] == 0
                                for key, value in call.get("function", {}).items():
                                    function[key] = function.get(key, "") + value
                    assert "data: [DONE]" in tool_sse and finish == "tool_calls"
                    assert function["name"] == "get_inventory"
                    assert json.loads(function["arguments"]) == {"item": "widget"}
                    assert "<tool_call>" not in leaked and "<function=" not in leaked
                    none_reply = json.loads(post("/v1/chat/completions", dict(body,
                        messages=[{"role": "user", "content": "Say exactly HELLO."}],
                        tools=TOOLS, tool_choice="none", max_tokens=32)))
                    assert not none_reply["choices"][0]["message"].get("tool_calls")
                    assert none_reply["choices"][0]["message"]["content"].strip() == "HELLO"
                    choices = {}
                    for choice in ("required", {"type": "function", "function": {"name": "get_inventory"}}):
                        selected = json.loads(post("/v1/chat/completions", dict(body,
                            messages=[{"role": "user", "content": "Look up inventory for widget."}],
                            tools=TOOLS, tool_choice=choice, max_tokens=128)))
                        calls = selected["choices"][0]["message"]["tool_calls"]
                        assert calls[0]["function"]["name"] == "get_inventory"
                        assert json.loads(calls[0]["function"]["arguments"]) == {"item": "widget"}
                        choices[str(choice)] = selected
                    record["tool_qualification"] = {"passed": True, "loops": 4,
                        "executed": executed, "turns": turns, "streamed_function": function,
                        "streamed_finish": finish, "none": none_reply, "required_and_named": choices}
                    record["passed"] = True
                args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                print(json.dumps(record, indent=2))
            except Exception as error:
                record.update(passed=False, failure=repr(error))
                args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                raise
            finally:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait(timeout=10)
                args.out.with_suffix(".log").write_bytes(logpath.read_bytes())
                log.close()
                # Also runs on failed requests; inherited handles release asynchronously.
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
