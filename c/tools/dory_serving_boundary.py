#!/usr/bin/env python3
"""CPU-testable observers for EXP-SERVE-BOUNDARY-001; never launches inference.

No runtime monkeypatch or production dispatch change. Prefix lines must be
collected from the private worker's OS stderr, not contextlib.redirect_stderr.
"""
import hashlib
import contextlib
import json
from pathlib import Path
import re
import subprocess
import time
from unittest.mock import patch


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def request_body(content, model):
    return {
        "model": model, "messages": [{"role": "user", "content": content}],
        "max_tokens": 32, "temperature": 0.0, "top_p": 1.0,
        "stream": True, "stream_options": {"include_usage": True},
        "enable_thinking": False, "reasoning_effort": "none",
        "tool_choice": "none", "cache_slot": 0,
    }


def prepare(body):
    """Narrow initial experiment only; refuse silent expansion to other routes."""
    import openai_server as gateway
    messages = body.get("messages")
    if (not isinstance(body.get("model"), str) or not body["model"]
            or not isinstance(messages, list) or len(messages) != 1
            or not isinstance(messages[0], dict)
            or set(messages[0]) != {"role", "content"}
            or messages[0]["role"] != "user"
            or not isinstance(messages[0]["content"], str)):
        raise ValueError("single plain-text user message required")
    expected = request_body(messages[0]["content"], body.get("model"))
    if (json.dumps(body, sort_keys=True) != json.dumps(expected, sort_keys=True)
            or gateway.ARCH != "dory" or gateway.CHAT_FLAVOR not in (None, "dory")):
        raise ValueError("request or chat flavor outside the matched G0 contract")
    maximum, temperature, top_p, grammar, _ = gateway.generation_options(body, 32)
    prompt = gateway.render_chat_dory(
        messages, enable_thinking=False, reasoning_effort="none",
        tool_choice="none", add_generation_prompt=True)
    stops, ignore = gateway.stop_policy(body, True)
    return prompt, {
        "max_tokens": maximum, "temperature": temperature, "top_p": top_p,
        "cache_slot": 0, "grammar": grammar, "stop_sequences": list(stops),
        "ignore_leading_stop": ignore, "thinking": False, "tools": False,
    }


REQUIRED_ENV = {
    "DORY_EXPERIMENTAL_PROFILE": "qualified-v1", "CTX": "2048",
    "DORY_LOOPS": "4", "DORY_KV_CACHE": "per_loop", "COLI_CUDA": "1",
    "GQ_EXACT": "1", "DORY_CUDA_RESIDENT": "1", "COLI_CUDA_F32T": "0",
    "DORY_PREFILL_BATCH": "8", "DORY_PREFIX_REUSE": "1",
    "DORY_CUDA_WEIGHT_ARENA": "1", "COLI_CUDA_BD_FLOAT_PACKED": "1",
    "COLI_CUDA_BD_FLOAT_PACKED_DECODE": "1", "DORY_CPU_SAMPLE_RADIX": "1",
    "DORY_CUDA_TIMING": "0", "KV_SLOTS": "1", "NGEN": "32",
    "SERVE": "1", "SERVE_BATCH": "1",
}


def environment_contract(env):
    """Validate actual child environment, not requested setdefault inputs."""
    if any(env.get(k) != v for k, v in REQUIRED_ENV.items()):
        raise ValueError("effective qualified environment mismatch")
    off = ("DORY_CUDA_Q_NORM_SCALE", "DORY_CUDA_GROUP_PROJECTIONS",
           "COLI_DEBUG", "COLI_LOGIT_DUMP", "COLI_CUDA_BD_FLOAT_STATIC",
           "COLI_CUDA_BD_FLOAT_SUMS")
    for key in off:
        if env.get(key) not in (None, "", "0"):
            raise ValueError("experimental/debug override: " + key)
    if env.get("DORY_ACTIVITY_DLL") or env.get("DORY_ACTIVITY_OUT"):
        raise ValueError("tracing is not admitted")
    on = ("COLI_CUDA_BD_FLOAT", "COLI_CUDA_DORY_ATTN_FUSED")
    for key in on:
        if env.get(key) not in (None, "", "1"):
            raise ValueError("retained dispatch override: " + key)
    allowed = (set(REQUIRED_ENV) | set(off) | set(on) |
               {"DORY_ACTIVITY_DLL", "DORY_ACTIVITY_OUT", "COLI_CUDA_DEVICE"})
    if any(k.startswith(("DORY_", "COLI_CUDA_", "COLI_GPU_")) and k not in allowed
           for k in env):
        raise ValueError("unreviewed engine override")
    # dory_serve.h reads THREADS, while OpenMP may consume its own setting.
    threads = env.get("THREADS")
    if not threads or re.fullmatch(r"[0-9]+", threads) is None or not 1 <= int(threads) <= 256:
        raise ValueError("explicit THREADS required")
    if not env.get("SNAP"):
        raise ValueError("effective snapshot path required")
    keys = (set(REQUIRED_ENV) | set(off) | set(on) |
            {"THREADS", "SNAP", "CUDA_VISIBLE_DEVICES", "COLI_CUDA_DEVICE"} |
            {k for k in env if k.startswith(("OMP_", "KMP_", "GOMP_"))})
    return {k: env.get(k) for k in sorted(keys)}


@contextlib.contextmanager
def capture_engine_stderr(executable, destination):
    """Scoped private-worker hook. Close the owned Engine before leaving.

    File capture cannot fill a pipe or turn reader scheduling into engine timing.
    The caller must use a fresh process, one engine and one slot, with no
    concurrent subprocess spawning while this hook is installed.
    """
    selected = Path(executable).resolve()
    original = subprocess.Popen
    children = []
    with Path(destination).open("xb") as stream:
        def spawn(command, *args, **kwargs):
            if not isinstance(command, (list, tuple)) or Path(command[0]).resolve() != selected:
                raise ValueError("unexpected child in private capture scope")
            if kwargs.get("stderr") is not None:
                raise ValueError("stderr already redirected")
            if children:
                raise ValueError("only one engine permitted per worker")
            child = original(command, *args, **dict(kwargs, stderr=stream))
            children.append(child)
            return child

        try:
            with patch.object(subprocess, "Popen", side_effect=spawn):
                yield
        finally:
            stream.flush()
            if len(children) != 1 or children[0].poll() is None:
                raise ValueError("capture requires one completed owned child; caller must close in finally")


class Boundary:
    def __init__(self, clock=time.perf_counter_ns):
        self.clock = clock
        self.start = clock()
        self.events = []

    def mark(self, kind):
        now = self.clock()
        if now < (self.events[-1][1] if self.events else self.start):
            raise ValueError("non-monotonic boundary clock")
        self.events.append((kind, now))
        return (now - self.start) / 1e9

    def times(self, kind):
        return [(t - self.start) / 1e9 for k, t in self.events if k == kind]


class SSECapture:
    """Receives complete SSE lines; chunk intervals are not token ITL."""
    def __init__(self, clock=time.perf_counter_ns):
        self.boundary = Boundary(clock)
        self.data = []
        self.content = []
        self.finish = None
        self.usage = None
        self.done = False

    def headers(self):
        if self.boundary.times("headers"):
            raise ValueError("duplicate headers")
        self.boundary.mark("headers")

    def feed_line(self, line):
        text = line.decode("utf-8").rstrip("\r\n")
        if text.startswith(":"):
            return
        if text.startswith("data:"):
            if not self.boundary.times("headers"):
                raise ValueError("SSE data before headers")
            if self.done:
                raise ValueError("data after DONE")
            self.data.append(text[5:].lstrip(" "))
        elif not text and self.data:
            payload = "\n".join(self.data)
            self.data.clear()
            if payload == "[DONE]":
                if self.finish is None or self.usage is None:
                    raise ValueError("DONE before finish/usage")
                self.done = True
                self.boundary.mark("done")
                return
            event = json.loads(payload)
            if not isinstance(event, dict):
                raise ValueError("malformed SSE event")
            if "error" in event:
                raise ValueError("stream error")
            if event.get("usage") is not None:
                if self.usage is not None or self.finish is None:
                    raise ValueError("duplicate/early usage")
                if not isinstance(event["usage"], dict):
                    raise ValueError("malformed usage")
                self.usage = event["usage"]
            choices = event.get("choices", [])
            if not isinstance(choices, list) or len(choices) > 1:
                raise ValueError("multiple/malformed choices")
            for choice in choices:
                if not isinstance(choice, dict):
                    raise ValueError("malformed choice")
                if type(choice.get("index")) is not int or choice["index"] != 0:
                    raise ValueError("unexpected choice")
                delta = choice.get("delta", {})
                if not isinstance(delta, dict):
                    raise ValueError("malformed delta")
                if delta.get("reasoning_content") or delta.get("tool_calls"):
                    raise ValueError("non-plain output outside G0 contract")
                chunk = delta.get("content")
                if chunk is not None and not isinstance(chunk, str):
                    raise ValueError("malformed content")
                if chunk:
                    if self.finish is not None:
                        raise ValueError("content after finish")
                    self.content.append(chunk)
                    self.boundary.mark("content")
                if choice.get("finish_reason") is not None:
                    if (self.finish is not None or not self.content
                            or choice["finish_reason"] not in ("stop", "length")):
                        raise ValueError("invalid/duplicate finish")
                    self.finish = choice["finish_reason"]
                    self.boundary.mark("finish")

    def report(self):
        if (not self.done or self.data or not self.content or self.usage is None
                or not self.boundary.times("headers")):
            raise ValueError("incomplete visible-content stream")
        if any(type(self.usage.get(k)) is not int or self.usage[k] <= 0
               for k in ("prompt_tokens", "completion_tokens", "total_tokens")):
            raise ValueError("missing/invalid token usage")
        if self.usage["total_tokens"] != self.usage["prompt_tokens"] + self.usage["completion_tokens"]:
            raise ValueError("inconsistent token usage")
        content = self.boundary.times("content")
        return {
            "text_sha256": text_hash("".join(self.content)),
            "ttft_seconds": content[0], "total_seconds": self.boundary.times("done")[0],
            "headers_seconds": self.boundary.times("headers")[0],
            "finish_seconds": self.boundary.times("finish")[0],
            "chunk_intervals_seconds": [b - a for a, b in zip(content, content[1:])],
            "finish_reason": self.finish, "usage": self.usage,
            "interval_unit": "visible content chunk, not tokenizer token",
        }


PREFIX = re.compile(
    r"\[Dory prefix\] prompt=(\d+) reused=(\d+) snapshot_bytes=(\d+) device_bytes=(\d+)")


class PrefixCapture:
    """Single-slot, one-outstanding-request FIFO; diagnostic has no request ID."""
    def __init__(self):
        self.rows = []

    def feed_line(self, line):
        text = line.decode("utf-8").strip()
        if not text.startswith("[Dory prefix]"):
            return
        match = PREFIX.fullmatch(text)
        if match is None:
            raise ValueError("malformed prefix diagnostic")
        prompt, reused, host, device = map(int, match.groups())
        if prompt < 1 or not 0 <= reused <= prompt:
            raise ValueError("invalid prefix counts")
        self.rows.append(dict(prompt_tokens=prompt, reused_tokens=reused,
                              snapshot_bytes=host, device_bytes=device))

    def associate(self, turns):
        if len(turns) != len(self.rows):
            raise ValueError("missing/extra prefix diagnostics")
        result = []
        for turn, row in zip(turns, self.rows):
            if row["prompt_tokens"] != turn["prompt_tokens"]:
                raise ValueError("prefix/ACCEPT token count mismatch")
            expected = turn["expected_prefix"]
            wanted = {"miss": 0, "hit": row["prompt_tokens"]}.get(expected)
            if wanted is None or row["reused_tokens"] != wanted:
                raise ValueError("unexpected or partial prefix reuse")
            if expected == "hit" and row["device_bytes"] <= 0:
                raise ValueError("GPU snapshot not established")
            result.append(dict(row, label=turn["label"], outcome=expected,
                               correlation="single-slot serial ordinal; not request-ID provenance"))
        return result


class ObservedEngine:
    """Observer wrapper for the private harness; callbacks and args pass through."""
    def __init__(self, engine, clock=time.perf_counter_ns):
        self.engine, self.clock, self.turns = engine, clock, []

    def __getattr__(self, key):
        return getattr(self.engine, key)

    def generate(self, prompt, maximum, temperature, top_p, on_text, *args, **kwargs):
        boundary = Boundary(self.clock)
        row = dict(prompt_sha256=text_hash(prompt), prompt_bytes=len(prompt.encode("utf-8")),
                   maximum=maximum, temperature=temperature, top_p=top_p,
                   cache_slot=args[0] if args else kwargs.get("cache_slot", 0),
                   grammar=kwargs.get("grammar"), logprobs=kwargs.get("logprobs", 0))
        accepted, raw = [], []
        original = kwargs.get("on_accept")

        def accept(info=None):
            if accepted:
                raise ValueError("duplicate ACCEPT")
            boundary.mark("accept")
            accepted.append(info)
            if original:
                original(info)

        def receive(text):
            if text:
                if not accepted:
                    raise ValueError("callback before ACCEPT")
                boundary.mark("callback")
                raw.append(text)
            on_text(text)

        kwargs["on_accept"] = accept
        stats = self.engine.generate(prompt, maximum, temperature, top_p, receive, *args, **kwargs)
        boundary.mark("complete")
        if len(accepted) != 1 or not accepted[0] or not boundary.times("callback"):
            raise ValueError("missing ACCEPT/nonempty callback")
        if accepted[0]["prompt_tokens"] != stats["prompt_tokens"]:
            raise ValueError("ACCEPT/DONE token count mismatch")
        row.update(stats=stats, raw_text_sha256=text_hash("".join(raw)),
                   accept_seconds=boundary.times("accept")[0],
                   callback_seconds=boundary.times("callback"),
                   engine_seconds=boundary.times("complete")[0])
        self.turns.append(row)
        return stats


def verify_http_turn(report, turn):
    for key in ("prompt_tokens", "completion_tokens"):
        if report["usage"][key] != turn["stats"][key]:
            raise ValueError("SSE/engine usage mismatch")
    expected = "length" if turn["stats"]["length_limited"] else "stop"
    if report["finish_reason"] != expected:
        raise ValueError("SSE/engine finish mismatch")


def native_turn(engine, body, on_text):
    """Same plain-text stop/thinking filters as the tested HTTP route."""
    import openai_server as gateway
    prompt, options = prepare(body)
    split = gateway.ThinkingStreamSplit(
        lambda _: (_ for _ in ()).throw(ValueError("unexpected reasoning")),
        on_text, initial_thinking=False)
    stop = gateway.StopFilter(options["stop_sequences"], split.feed,
                              options["ignore_leading_stop"])
    stats = engine.generate(
        prompt, options["max_tokens"], options["temperature"], options["top_p"],
        stop.feed, 0, grammar=None, stopped=stop.stopped)
    stop.finish()
    split.close()
    return stats
