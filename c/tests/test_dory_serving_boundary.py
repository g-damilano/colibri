import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import openai_server as gateway
from family_registry import family_by_id
from test_openai_server import FakeProcess, _spawn_test_server, _post_chat
from tools.dory_serving_boundary import (
    Boundary, ObservedEngine, PrefixCapture, REQUIRED_ENV, SSECapture,
    capture_engine_stderr, environment_contract, native_turn, prepare,
    request_body, text_hash, verify_http_turn,
)


class Clock:
    def __init__(self):
        self.n = 0

    def __call__(self):
        self.n += 1_000_000
        return self.n


def event(capture, value):
    payload = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    capture.feed_line(("data: " + payload + "\n").encode())
    capture.feed_line(b"\n")


class BoundaryUnitTests(unittest.TestCase):
    def test_content_not_role_headers_reasoning_or_keepalive(self):
        c = SSECapture(Clock())
        c.headers()
        event(c, {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
        c.feed_line(b": keepalive\n")
        event(c, {"choices": [{"index": 0, "delta": {"content": "Hé"}}]})
        event(c, {"choices": [{"index": 0, "delta": {"content": "llo"}}]})
        event(c, {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        event(c, {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2,
                                         "total_tokens": 9}})
        event(c, "[DONE]")
        row = c.report()
        self.assertEqual(row["ttft_seconds"], .002)
        self.assertEqual(row["headers_seconds"], .001)
        self.assertEqual(row["chunk_intervals_seconds"], [.001])
        self.assertEqual(row["text_sha256"], text_hash("Héllo"))
        self.assertIn("not tokenizer", row["interval_unit"])

    def test_stream_rejects_incomplete_error_and_wrong_events(self):
        for payload in ("[DONE]", {"error": {"message": "failed"}},
                        {"choices": [{"index": 1, "delta": {"content": "bad"}}]},
                        {"choices": [{"index": 0, "delta": {"reasoning_content": "hidden"}}]}):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    capture = SSECapture(Clock())
                    capture.headers()
                    event(capture, payload)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            SSECapture().report()

    def test_clock_rejects_reversal(self):
        clock = iter((2, 1))
        with self.assertRaisesRegex(ValueError, "monotonic"):
            Boundary(lambda: next(clock)).mark("headers")

    def test_sse_order_types_and_usage_gates(self):
        with self.assertRaisesRegex(ValueError, "before headers"):
            event(SSECapture(), {"choices": []})
        bad_events = [
            {"choices": [], "usage": {"prompt_tokens": 7}},
            {"choices": [{"index": 0, "finish_reason": "stop"}]},
            {"choices": [{"index": 0}, {"index": 0}]},
            {"choices": [{"index": 0, "delta": {"content": 1}}]},
            {"choices": [{"index": 0, "delta": []}]},
            [],
        ]
        for payload in bad_events:
            with self.subTest(payload=payload):
                c = SSECapture()
                c.headers()
                with self.assertRaises(ValueError):
                    event(c, payload)
        turn = {"stats": {"prompt_tokens": 7, "completion_tokens": 2, "length_limited": True}}
        valid = {"usage": {"prompt_tokens": 7, "completion_tokens": 2}, "finish_reason": "length"}
        verify_http_turn(valid, turn)
        for bad in (dict(valid, finish_reason="stop"),
                    dict(valid, usage={"prompt_tokens": 8, "completion_tokens": 2})):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    verify_http_turn(bad, turn)

    def test_observer_rejects_callback_before_accept_and_duplicate_accept(self):
        for duplicate in (False, True):
            def generate(prompt, maximum, temperature, top_p, on_text, **kwargs):
                if duplicate:
                    kwargs["on_accept"]({"prompt_tokens": 7})
                    kwargs["on_accept"]({"prompt_tokens": 7})
                else:
                    on_text("early")
            with self.subTest(duplicate=duplicate):
                with self.assertRaises(ValueError):
                    ObservedEngine(Mock(generate=generate)).generate("p", 32, 0., 1., lambda _: None)

    def test_sse_rejects_corrupt_usage(self):
        for usage in ({"prompt_tokens": True, "completion_tokens": 2, "total_tokens": 3},
                      {"prompt_tokens": 7, "completion_tokens": 2},
                      {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 10},
                      {"prompt_tokens": 7, "completion_tokens": 0, "total_tokens": 7}):
            with self.subTest(usage=usage):
                c = SSECapture()
                c.headers()
                event(c, {"choices": [{"index": 0, "delta": {"content": "ok"}}]})
                event(c, {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                event(c, {"choices": [], "usage": usage})
                event(c, "[DONE]")
                with self.assertRaises(ValueError):
                    c.report()

    def test_prefix_ordinals_and_adverse_cases(self):
        p = PrefixCapture()
        p.feed_line(b"[unrelated] no model text\n")
        p.feed_line(b"[Dory prefix] prompt=7 reused=0 snapshot_bytes=4 device_bytes=8\n")
        p.feed_line(b"[Dory prefix] prompt=7 reused=7 snapshot_bytes=4 device_bytes=8\n")
        turns = [dict(label="miss", prompt_tokens=7, expected_prefix="miss"),
                 dict(label="hit", prompt_tokens=7, expected_prefix="hit")]
        self.assertEqual([r["outcome"] for r in p.associate(turns)], ["miss", "hit"])
        for mutation in ("missing", "count", "partial", "no_device"):
            with self.subTest(mutation=mutation):
                bad = copy.deepcopy(p)
                if mutation == "missing":
                    bad.rows.pop(0)
                elif mutation == "count":
                    bad.rows[0]["prompt_tokens"] = 8
                elif mutation == "partial":
                    bad.rows[1]["reused_tokens"] = 1
                else:
                    bad.rows[1]["device_bytes"] = 0
                with self.assertRaises(ValueError):
                    bad.associate(turns)
        for line in (b"[Dory prefix] bad", b"[Dory prefix] prompt=2 reused=3 snapshot_bytes=0 device_bytes=0"):
            with self.subTest(line=line):
                with self.assertRaises(ValueError):
                    PrefixCapture().feed_line(line)

    def test_os_stderr_capture_not_python_redirect(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "stderr.private"
            with capture_engine_stderr(sys.executable, output):
                subprocess.run([sys.executable, "-c",
                                "import os;os.write(2,b'[Dory prefix] prompt=7 reused=0 snapshot_bytes=4 device_bytes=8\\n')"],
                               check=True, timeout=10)
            p = PrefixCapture()
            for line in output.read_bytes().splitlines():
                p.feed_line(line)
            self.assertEqual(p.rows[0]["reused_tokens"], 0)
            with self.assertRaises(FileExistsError):
                with capture_engine_stderr(sys.executable, output):
                    pass

    def test_environment_rejects_overrides_and_does_not_publish_secrets(self):
        env = dict(REQUIRED_ENV, THREADS="8", SNAP="fixture", COLI_API_KEY="private-fixture")
        result = environment_contract(env)
        self.assertNotIn("COLI_API_KEY", result)
        for key, value in (("COLI_CUDA", "0"), ("DORY_CUDA_Q_NORM_SCALE", "1"),
                           ("DORY_ACTIVITY_DLL", "trace"), ("THREADS", "0"),
                           ("COLI_CUDA_TC_INT4", "1"), ("COLI_GPU_FAIL_AFTER", "1"),
                           ("COLI_CUDA_BD_FLOAT", "0"), ("SNAP", ""),
                           ("THREADS", "257"), ("THREADS", "８")):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    environment_contract(dict(env, **{key: value}))

    def test_capture_scope_failure_paths(self):
        for mode in ("zero", "two", "foreign", "redirected", "running", "exception"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                child = Mock()
                child.poll.return_value = None if mode == "running" else 0
                error = RuntimeError if mode == "exception" else ValueError
                with patch.object(subprocess, "Popen", return_value=child):
                    with self.assertRaises(error):
                        with capture_engine_stderr(sys.executable, Path(folder) / "capture"):
                            if mode == "zero":
                                continue
                            if mode == "foreign":
                                subprocess.Popen(["not-the-selected-engine"])
                            elif mode == "redirected":
                                subprocess.Popen([sys.executable], stderr=subprocess.PIPE)
                            else:
                                subprocess.Popen([sys.executable])
                                if mode == "two":
                                    subprocess.Popen([sys.executable])
                                if mode == "exception":
                                    raise RuntimeError("incomplete worker")


class RealTransportG0Tests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(gateway, "ARCH", "dory"))
        self.enterContext(patch.object(gateway, "CHAT_FLAVOR", None))
        # Adverse parent defaults must not alter our explicit request.
        self.enterContext(patch.dict(os.environ, {"COLI_THINK": "1", "COLI_TEMP": "1.7",
                                                  "COLI_DEBUG": "0"}))

    def make_engine(self, length_limited=False):
        def respond(process, frame):
            if not frame.startswith(b"SUBMIT "):
                return
            rid = frame.split()[1]
            process.stdout.feed(b"ACCEPT " + rid + b" 7\n")
            process.stdout.feed(b"DATA " + rid + b" 2\nH\xc3\n")
            process.stdout.feed(b"DATA " + rid + b" 4\n\xa9llo\n")
            process.stdout.feed(b"DONE " + rid + b" STAT 2 50 0 1 7 " +
                                (b"1\n" if length_limited else b"0\n"))

        process = FakeProcess(respond)
        env = dict(DORY_EXPERIMENTAL_PROFILE="qualified-v1", THREADS="8", CTX="2048",
                   DORY_LOOPS="4", DORY_KV_CACHE="per_loop", COLI_CUDA="1")
        with patch.object(gateway.subprocess, "Popen", return_value=process) as popen:
            engine = gateway.Engine("fixture-engine", "missing-fixture-model", env=env,
                                    max_tokens=32, family=family_by_id("dory"))
        self.addCleanup(engine.close)
        return engine, process, environment_contract(popen.call_args.kwargs["env"])

    def test_actual_http_and_native_submit_bytes_and_environment_match(self):
        for content in ("Hé", "Reference item: alpha beta gamma delta.\n" * 160 +
                        "List the integers 1 through 50 separated by commas, with no explanation."):
            for limited in (False, True):
                with self.subTest(content_bytes=len(content.encode()), length_limited=limited):
                    self.assert_transport_case(content, limited)

    def assert_transport_case(self, content, length_limited):
        body = request_body(content, "test-model")
        prompt, settings = prepare(body)
        literal = ("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n" + content +
                   "<|im_end|>\n<|im_start|>assistant\n<think></think>")
        self.assertEqual(prompt, literal)
        self.assertEqual(settings["temperature"], 0)
        http_engine, http_process, http_env = self.make_engine(length_limited)
        http_observer = ObservedEngine(http_engine)
        base = _spawn_test_server(self, http_observer, max_tokens=32)
        capture = SSECapture()
        with _post_chat(base, body) as response:
            capture.headers()
            for line in response:
                capture.feed_line(line)
        http_row = capture.report()
        native_engine, native_process, native_env = self.make_engine(length_limited)
        native_observer = ObservedEngine(native_engine)
        chunks = []
        stats = native_turn(native_observer, body, chunks.append)
        expected = (f"SUBMIT 1 0 {len(literal.encode())} 32 0 1\n" + literal + "\n").encode()
        self.assertEqual(http_process.writes, [expected])
        self.assertEqual(native_process.writes, [expected])
        self.assertEqual(http_env, native_env)
        self.assertEqual(http_row["text_sha256"], text_hash("".join(chunks)))
        self.assertEqual(http_row["usage"]["completion_tokens"], stats["completion_tokens"])
        self.assertEqual(http_row["finish_reason"], "length" if length_limited else "stop")
        verify_http_turn(http_row, http_observer.turns[0])
        for key in ("prompt_sha256", "maximum", "temperature", "top_p", "cache_slot",
                    "grammar", "logprobs", "raw_text_sha256"):
            self.assertEqual(http_observer.turns[0][key], native_observer.turns[0][key])
        self.assertEqual(http_observer.turns[0]["stats"]["prompt_tokens"], 7)

    def test_request_expansion_fails_closed(self):
        for key, value in (("enable_thinking", True), ("top_p", .9), ("stop", ["STOP"]),
                           ("suffix", "bad"), ("tools", []), ("cache_slot", 1),
                           ("stream", 1), ("enable_thinking", 0), ("cache_slot", False),
                           ("stream_options", {"include_usage": 1}), ("messages", [None])):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    prepare(dict(request_body("Hi", "test-model"), **{key: value}))
