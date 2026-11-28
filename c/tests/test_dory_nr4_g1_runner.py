import json
from pathlib import Path
import struct
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch

from tools import dory_nr4_g1_fixtures as fixtures
from tools import dory_nr4_g1_runner as runner


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.corpus = self.root / "corpus"
        self.manifest, manifest_sha = fixtures.prepare(self.corpus)
        self.identity = dict(schema=1, kind="cpu_protocol_standin", device=0, sources=[],
                             manifest_sha256=manifest_sha)
        for mode, macro in (("reference", 0), ("candidate", 1)):
            path = self.root / f"{mode}.cpu-only"
            path.write_text(f"CPU protocol fixture stand-in {macro}")
            self.identity[mode] = dict(path=str(path), sha256=runner.digest(path), macro=macro)
        source = Path(runner.__file__)
        self.identity["sources"] = [dict(path=str(source), sha256=runner.digest(source))]
        self.calls = []

    def transport(self, corpus, case, mode, identity):
        self.calls.append((case["id"], mode))
        d = case["expected_dispatch"]
        return dict(schema=1, case_id=case["id"], mode=mode,
                    macro=identity[mode]["macro"],
                    exit_code=0,
                    cleanup_verified=True,
                    worker_sha256=identity[mode]["sha256"],
                    input_sha256={k: v["sha256"] for k, v in case["files"].items()},
                    requested_cap=case["shared_cap"], queried_cap=99 * 1024,
                    status="ok" if d else "rejected", launches=1 if d else 0,
                    output=b"\0" * case["output_bytes"] if d else b"",
                    dispatch=d, grid=[min((case["outputs"] + 7) // 8, 1024),
                                      len(d["live_rows"])] if d else None,
                    float_path=True, packed=True, threads=256, device=0,
                    launch_error_checked=True, synchronized=True)

    def test_all_cases_cpu_simulation(self):
        result = runner.compare_corpus(self.corpus, self.identity, self.transport, cpu_standin=True)
        self.assertTrue(result["passed"])
        self.assertEqual(result["cases"], 128)
        self.assertEqual(len(self.calls), 256)
        self.assertEqual(result["gpu_runs"], 0)
        self.assertEqual(result["device_correctness"], "UNQUALIFIED")

    def test_default_admission_denies_before_transport(self):
        with self.assertRaisesRegex(runner.GateError, "GPU HOLD"):
            runner.compare_corpus(self.corpus, self.identity, self.transport)
        self.assertEqual(self.calls, [])

    def test_cuda_kind_cannot_use_cpu_flag(self):
        self.identity["kind"] = "cuda_fixture_worker"
        with self.assertRaisesRegex(runner.GateError, "GPU HOLD"):
            runner.compare_corpus(self.corpus, self.identity, self.transport, cpu_standin=True)
        self.assertEqual(self.calls, [])

    def test_stale_binary_stops_before_transport(self):
        Path(self.identity["candidate"]["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(runner.GateError, "binary identity"):
            runner.compare_corpus(self.corpus, self.identity, self.transport, cpu_standin=True)
        self.assertEqual(self.calls, [])

    def test_complete_bitwise_finite_and_signed_zero(self):
        pack = lambda *v: struct.pack("<" + "f" * len(v), *v)
        for a, b, size, reason in (
                (pack(0), pack(-0.), 4, "bitwise"),
                (pack(1), pack(1, 1), 4, "length"),
                (pack(float("nan")), pack(float("nan")), 4, "nonfinite"),
                (pack(float("inf")), pack(float("inf")), 4, "nonfinite"),
                (pack(1, 2), pack(1, 3), 8, "bitwise")):
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(runner.GateError, reason):
                    runner.compare_buffers(a, b, size)
        self.assertIsNone(runner.compare_buffers(pack(0), pack(0), 4)["cosine"])
        self.assertEqual(runner.compare_buffers(pack(1), pack(1), 4)["cosine"], 1)

    def test_dispatch_sync_and_identity_fail_closed(self):
        case = next(c for c in self.manifest["cases"] if c["expected_dispatch"])
        good = self.transport(self.corpus, case, "reference", self.identity)
        changes = dict(float_path=False, packed=False, synchronized=False,
                       launch_error_checked=False, threads=32, device=1,
                       grid=[1, 99], worker_sha256="wrong", input_sha256={},
                       dispatch={}, queried_cap=0, requested_cap=-1,
                       mode="candidate", macro=1, status="rejected", launches=0, exit_code=1,
                       cleanup_verified=False)
        for field, value in changes.items():
            with self.subTest(field=field):
                with self.assertRaises(runner.GateError):
                    runner.validate_response(case, "reference", dict(good, **{field: value}),
                                             self.identity)

    def test_rejections_require_no_launch_and_no_output(self):
        case = next(c for c in self.manifest["cases"] if not c["expected_dispatch"])
        good = self.transport(self.corpus, case, "reference", self.identity)
        for change in (dict(launches=1), dict(output=b"bad"), dict(status="ok")):
            with self.assertRaises(runner.GateError):
                runner.validate_response(case, "reference", dict(good, **change), self.identity)

    def test_mismatch_stops_before_next_case(self):
        def bad(*args):
            response = self.transport(*args)
            if args[2] == "candidate":
                response["output"] = b"\x01" + response["output"][1:]
            return response
        with self.assertRaisesRegex(runner.GateError, "bitwise"):
            runner.compare_corpus(self.corpus, self.identity, bad, cpu_standin=True)
        self.assertEqual(len(self.calls), 2)

    def test_input_mutation_during_transport_is_rejected(self):
        def bad(corpus, case, mode, identity):
            response = self.transport(corpus, case, mode, identity)
            path = corpus / case["files"]["weights.u32le"]["path"]
            path.write_bytes(b"changed")
            return response
        with self.assertRaisesRegex(runner.GateError, "input changed"):
            runner.compare_corpus(self.corpus, self.identity, bad, cpu_standin=True)
        self.assertEqual(len(self.calls), 1)

    def test_wrong_corpus_identity_is_rejected(self):
        self.identity["manifest_sha256"] = "wrong"
        with self.assertRaisesRegex(runner.GateError, "manifest identity"):
            runner.compare_corpus(self.corpus, self.identity, self.transport, cpu_standin=True)
        self.assertEqual(self.calls, [])

    def test_cli_has_no_admission_override(self):
        identity = self.root / "identity.json"
        identity.write_text(json.dumps(self.identity))
        with patch("sys.argv", ["runner", "--corpus", str(self.corpus),
                                "--identity", str(identity)]):
            with self.assertRaisesRegex(runner.GateError, "GPU HOLD"):
                runner.main()

    def test_check_only_cli_and_optimized_scope_rejection(self):
        identity = self.root / "identity.json"
        identity.write_text(json.dumps(self.identity))
        command = [sys.executable, "-O", runner.__file__, "--corpus", str(self.corpus),
                   "--identity", str(identity), "--check-only"]
        result = subprocess.run(command, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["gpu_execution"], "HOLD")
        self.assertEqual(report["gpu_runs"], 0)
        denied = subprocess.run(command[:-1], capture_output=True, timeout=20)
        self.assertNotEqual(denied.returncode, 0)
        self.assertIn(b"GPU HOLD", denied.stderr)
        path = self.corpus / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["gpu_execution"] = "GO"
        path.write_text(json.dumps(manifest))
        self.identity["manifest_sha256"] = runner.digest(path)
        identity.write_text(json.dumps(self.identity))
        result = subprocess.run(command, capture_output=True, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"invalid preparation scope", result.stderr)
