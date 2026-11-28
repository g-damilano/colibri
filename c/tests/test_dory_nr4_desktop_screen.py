import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from tools import dory_nr4_desktop_screen as screen
from tools import dory_nr4_g1_runner as runner


class DesktopScreenTests(unittest.TestCase):
    def test_authority_precedes_identity_and_reads(self):
        with patch.object(runner, "check_identity") as check:
            with self.assertRaisesRegex(runner.GateError, "authorization"):
                screen.run("missing", {}, "missing")
            check.assert_not_called()

    def test_eight_starts_expiry_and_failed_latch(self):
        now = [0.]
        budget = screen.Budget(clock=lambda: now[0])
        for _ in range(8):
            budget.reserve()
        with self.assertRaisesRegex(runner.GateError, "eight-start"):
            budget.reserve()
        budget = screen.Budget(clock=lambda: now[0])
        now[0] = 180.
        with self.assertRaisesRegex(runner.GateError, "expired"):
            budget.reserve()
        budget = screen.Budget()
        budget.failed = True
        with self.assertRaises(runner.GateError):
            budget.reserve()

    def test_fixed_balanced_plan_and_uuid(self):
        cases = [dict(id=key, expected_dispatch={}, output_bytes=4, format=113, width=512,
                      outputs=1, rows=2, row_words=88, shared_cap=101376,
                      files={"weights.u32le": {"path": "w"}, "activations.f32le": {"path": "x"}})
                 for key in screen.CASES]
        identity = dict(kind="cuda_fixture_worker", device=0, desktop_screen_uuid=screen.UUID,
                        reference={"path": "ref.exe"}, candidate={"path": "cand.exe"})
        calls = screen.commands("corpus", {"cases": cases}, identity, "out")
        self.assertEqual(len(calls), 8)
        self.assertEqual([c[1] for c in calls],
                         ["reference", "candidate", "candidate", "reference"] * 2)
        self.assertTrue(all(len(c[2]) == 14 and c[2][1:4] ==
                            [screen.SWITCH, screen.UUID, "--case"] for c in calls))
        identity["desktop_screen_uuid"] = "0" * 32
        with self.assertRaisesRegex(runner.GateError, "UUID"):
            screen.commands("corpus", {"cases": cases}, identity, "out")

    def test_strict_gate_unchanged(self):
        with self.assertRaisesRegex(runner.GateError, "GPU HOLD"):
            runner.admit_gpu({"kind": "cuda_fixture_worker", "desktop_screen_uuid": screen.UUID})

    @unittest.skipUnless(sys.platform == "win32", "MSVC CPU guard validation")
    def test_native_guard_with_CPU_cuda_stubs(self):
        setup = Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-msvc\setup_x64.cmd")
        if not setup.is_file():
            self.skipTest("local MSVC helper unavailable")
        tests = Path(__file__).resolve().parent
        # Compile the actual main text against CPU-only stubs, not CUDA.
        main = (tests / "dory_nr4_desktop_worker.cu").read_text().split("#undef main", 1)[1]
        prefix = ('#include <cstdio>\n#include <cstring>\n#include "dory_nr4_request.h"\n'
                  'struct cudaDeviceProp{int major,minor;struct{char bytes[16];}uuid;};\n'
                  'const int cudaSuccess=0;\n'
                  'int cudaGetDeviceProperties(cudaDeviceProp*,int){return 99;}\n'
                  'int dory_nr4_prepared_device_case(const Nr4Request*){return 98;}\n')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, exe = root / "guard.cpp", root / "guard.exe"
            source.write_text(prefix + main)
            command = root / "build.cmd"
            command.write_text(f'@echo off\ncall "{setup}"\n'
                               f'cl /nologo /W3 /WX /I"{tests}" "{source}" /Fe:"{exe}"\n'
                               'exit /b %errorlevel%\n')
            result = subprocess.run(["cmd", "/d", "/c", str(command)], cwd=root,
                                    capture_output=True, timeout=30,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(result.returncode, 0, result.stdout.decode(errors="replace"))
            cases = [(113, 512, 9, 2, 88), (114, 4096, 1, 3, 840),
                     (113, 2560, 9, 5, 440), (114, 4096, 9, 5, 840)]
            def run(argv):
                return subprocess.run([str(exe), *argv], capture_output=True, timeout=3,
                                      creationflags=subprocess.CREATE_NO_WINDOW).returncode
            for fields in cases:
                with self.subTest(fields=fields):
                    argv = [screen.SWITCH, screen.UUID, "--case",
                            *map(str, fields), "101376", "0", "w", "x", "y"]
                    # Stub returns failure4 only when the real pre-CUDA guard passes.
                    self.assertEqual(run(argv), 4)
                    for index, value in ((0, "--wrong"), (1, "g" * 32),
                                         (4, "256"), (8, "0"), (9, "1")):
                        changed = argv.copy()
                        changed[index] = value
                        self.assertEqual(run(changed), 2)

    @unittest.skipUnless(sys.platform == "win32", "Windows private Job test")
    def test_real_cpu_executable_job_and_failure(self):
        # Deliberately CPU-only executable, not a CUDA worker or live GPU test.
        setup = Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-msvc\setup_x64.cmd")
        if not setup.is_file():
            self.skipTest("local MSVC helper unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "cpu.cpp"
            source.write_text('#include <cstdio>\nint main(int n,char**v){'
                              'if(n!=14)return 2;FILE*f=nullptr;'
                              'if(fopen_s(&f,v[13],"wb")||!f)return 3;'
                              'float x=1;fwrite(&x,4,1,f);fclose(f);'
                              'puts("{\\"status\\":\\"cpu_test\\"}");return 0;}\n')
            command = root / "build.cmd"
            command.write_text(f'@echo off\ncall "{setup}"\n'
                               f'cl /nologo /W3 /WX "{source}" /Fe:"{root / "cpu.exe"}"\n'
                               'exit /b %errorlevel%\n')
            result = subprocess.run(["cmd", "/d", "/c", str(command)], cwd=root,
                                    capture_output=True, timeout=30,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(result.returncode, 0, result.stdout.decode(errors="replace"))
            argv = [str(root / "cpu.exe"), screen.SWITCH, screen.UUID, "--case",
                    "113", "512", "1", "2", "88", "101376", "0", "w", "x",
                    str(root / "ok" / "output.f32")]
            raw, data = screen.invoke(argv, Path(argv[-1]), 4, screen.Budget())
            self.assertEqual(raw, {"status": "cpu_test"})
            self.assertEqual(data, b"\0\0\x80?")
            argv[-1] = str(root / "bad" / "output.f32")
            budget = screen.Budget()
            # A too-small output cap must fail; no retry/reset on that budget.
            with self.assertRaises(runner.GateError):
                screen.invoke(argv, Path(argv[-1]), 1, budget)
            self.assertTrue(budget.failed)
            self.assertEqual(budget.starts, 1)
