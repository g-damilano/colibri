import copy
from contextlib import ExitStack
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import dory_nr4_desktop_stage_a as stage
from tools import dory_nr4_desktop_screen as transport
from tools import dory_nr4_g1_runner as runner


class StageATests(unittest.TestCase):
    def setup_plan(self):
        plan = stage.load_plan()
        cases = []
        for row in plan["stage_A"]["cases"]:
            case = {k: row[k] for k in ("format", "width", "outputs", "rows", "pattern",
                                       "row_words", "output_bytes")}
            case.update(id=row["case_id"], expected_dispatch={}, shared_cap=101376,
                        files={"weights.u32le": {"path": "w", "sha256": row["weights_sha256"]},
                               "activations.f32le": {"path": "x",
                                                    "sha256": row["activations_sha256"]}})
            cases.append(case)
        identity = dict(kind="cuda_fixture_worker", device=0, desktop_screen_uuid=transport.UUID,
                        desktop_stage_a_plan_sha256=stage.PLAN_SHA,
                        manifest_sha256=plan["manifest_sha256"],
                        reference={"path": "ref.exe", "sha256": "a"},
                        candidate={"path": "cand.exe", "sha256": "b"})
        return plan, {"cases": cases}, identity

    def test_default_deny_before_plan_or_identity(self):
        with patch.object(stage, "load_plan") as load:
            with self.assertRaisesRegex(runner.GateError, "authorization"):
                stage.run("missing", {}, "missing")
            load.assert_not_called()

    def test_plan_exact_cases_balanced_and_larger_output(self):
        plan, manifest, identity = self.setup_plan()
        calls = stage.commands("corpus", manifest, identity, "out", plan)
        self.assertEqual(tuple(dict.fromkeys(c[0]["id"] for c in calls)), stage.CASES)
        self.assertEqual([c[1] for c in calls],
                         ["reference", "candidate", "candidate", "reference"] * 2)
        self.assertEqual(max(c[0]["output_bytes"] for c in calls), 288)
        self.assertEqual(sum(c[0]["output_bytes"] for c in calls), 1520)
        self.assertTrue(all(len(c[2]) == 14 for c in calls))
        self.assertFalse(set(stage.CASES) & set(transport.CASES))

    def test_drift_denied_before_commands(self):
        for kind in ("uuid", "plan", "macro", "geometry", "input"):
            plan, manifest, identity = self.setup_plan()
            if kind == "uuid":
                identity["desktop_screen_uuid"] = "0" * 32
            elif kind == "plan":
                identity["desktop_stage_a_plan_sha256"] = "x"
            elif kind == "macro":
                plan["stage_A"]["cases"][0]["macro_order"] = [0, 0]
            elif kind == "geometry":
                manifest["cases"][0]["width"] = 512
            else:
                manifest["cases"][0]["files"]["weights.u32le"]["sha256"] = "x"
            with self.subTest(kind=kind), self.assertRaises(runner.GateError):
                stage.commands("corpus", manifest, identity, "out", plan)

    def test_output_classes_and_zero_norm(self):
        data = struct.pack("<6I", 0, 0x80000000, 1, 0x80000001, 0x3f800000, 0xbf800000)
        self.assertEqual(stage.classify(data), dict(positive_zero=1, negative_zero=1,
                                                   subnormal=2, normal=2))
        self.assertIsNone(runner.compare_buffers(data[:8], data[:8], 8)["cosine"])
        for invalid in (b"", b"x", struct.pack("<I", 0x7f800000),
                        struct.pack("<I", 0xffc00000)):
            with self.subTest(data=invalid), self.assertRaises(runner.GateError):
                stage.classify(invalid)

    def test_first_pair_mismatch_stops_and_preserves_receipt(self):
        plan, manifest, identity = self.setup_plan()
        # CPU simulation only; no subprocess/worker invoked by these doubles.
        count = [0]
        def invoke(argv, output, size, budget):
            budget.reserve()
            count[0] += 1
            output.parent.mkdir()
            data = struct.pack("<f", float(count[0])) * (size // 4)
            output.write_bytes(data)
            return {}, data
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(patch.object(stage, "load_plan", return_value=plan))
            stack.enter_context(patch.object(runner, "check_identity"))
            stack.enter_context(patch.object(runner, "verified_corpus", return_value=manifest))
            stack.enter_context(patch.object(runner, "check_inputs"))
            stack.enter_context(patch.object(stage.process, "normalize"))
            stack.enter_context(patch.object(transport, "invoke", side_effect=invoke))
            out = Path(tmp) / "run"
            with self.assertRaisesRegex(runner.GateError, "bitwise mismatch"):
                stage.run("corpus", identity, out, authorized=True)
            result = json.loads((out / "result.json").read_text())
            self.assertFalse(result["passed"])
            self.assertEqual(result["starts"], 2)
            self.assertEqual(count[0], 2)
            self.assertEqual(len(result["pairs"]), 0)
            self.assertIn("mismatch", result["failure"])

    @unittest.skipUnless(sys.platform == "win32", "MSVC CPU-only guard checks")
    def test_actual_native_main_with_CPU_stubs(self):
        setup = Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-msvc\setup_x64.cmd")
        if not setup.is_file():
            self.skipTest("local MSVC helper unavailable")
        tests = Path(__file__).resolve().parent
        main = (tests / "dory_nr4_desktop_stage_a_worker.cu").read_text().split("#undef main", 1)[1]
        uuid = ",".join("0x" + transport.UUID[i:i+2] for i in range(0, 32, 2))
        prefix = ('#include <cstdio>\n#include <cstring>\n#include "dory_nr4_request.h"\n'
                  'struct cudaDeviceProp{int major,minor;struct{char bytes[16];}uuid;};\n'
                  'const int cudaSuccess=0;\n'
                  'int cudaGetDeviceProperties(cudaDeviceProp*p,int){p->major=12;p->minor=0;'
                  f'unsigned char u[16]={{{uuid}}};std::memcpy(p->uuid.bytes,u,16);return 0;}}\n'
                  'int dory_nr4_prepared_device_case(const Nr4Request*){return 98;}\n')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, exe = root / "guard.cpp", root / "guard.exe"
            source.write_text(prefix + main)
            cmd = root / "build.cmd"
            cmd.write_text(f'@echo off\ncall "{setup}"\n'
                           f'cl /nologo /W3 /WX /I"{tests}" "{source}" /Fe:"{exe}"\n'
                           'exit /b %errorlevel%\n')
            build = subprocess.run(["cmd", "/d", "/c", str(cmd)], cwd=root,
                                   capture_output=True, timeout=30,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(build.returncode, 0, build.stdout.decode(errors="replace"))
            def run(args):
                return subprocess.run([str(exe), *args], capture_output=True, timeout=3,
                                      creationflags=subprocess.CREATE_NO_WINDOW).returncode
            for row in stage.load_plan()["stage_A"]["cases"]:
                args = [transport.SWITCH, transport.UUID, "--case",
                        *[str(row[k]) for k in ("format", "width", "outputs", "rows", "row_words")],
                        "101376", "0", "w", "x", "y"]
                with self.subTest(case=row["case_id"]):
                    self.assertEqual(run(args), 98)
                    for index, value, code in ((0, "--wrong", 2), (1, "g"*32, 2),
                                               (1, "0"*32, 4), (8, "0", 2), (9, "1", 2)):
                        changed = args.copy()
                        changed[index] = value
                        self.assertEqual(run(changed), code)
            # Prior screen geometry is not an authorized Stage A shape.
            self.assertEqual(run([transport.SWITCH, transport.UUID, "--case", "113",
                                  "512", "9", "2", "88", "101376", "0", "w", "x", "y"]), 2)
