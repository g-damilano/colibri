from contextlib import ExitStack
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from tools import dory_nr4_desktop_boundary as boundary
from tools import dory_nr4_desktop_screen as transport
from tools import dory_nr4_g1_runner as runner
from tools import dory_nr4_g1_fixtures as fixtures


class BoundaryTests(unittest.TestCase):
    def setup_plan(self):
        plan = boundary.load_plan()
        cases = []
        for generation in plan["generations"]:
            for row in generation["cases"]:
                fmt = row["format"]
                cases.append(dict(id=row["case_id"], format=fmt, width=512, outputs=9,
                                  rows=8, pattern="mixed", row_words=88 if fmt == 113 else 105,
                                  shared_cap=row["shared_cap"], output_bytes=288,
                                  expected_dispatch=fixtures.dispatch(512, 8, row["shared_cap"]),
                                  files={"weights.u32le": {"path": "w", "sha256":
                                         plan["input_hashes"][f"weights_format{fmt}"]},
                                         "activations.f32le": {"path": "x", "sha256":
                                         plan["input_hashes"]["activations.f32le"]}}))
        identity = dict(kind="cuda_fixture_worker", device=0, desktop_screen_uuid=transport.UUID,
                        desktop_boundary_plan_sha256=boundary.PLAN_SHA,
                        manifest_sha256=plan["manifest_sha256"],
                        reference={"path": "ref.exe", "sha256": "a", "macro": 0},
                        candidate={"path": "cand.exe", "sha256": "b", "macro": 1})
        return plan, {"cases": cases}, identity

    def test_authorization_precedes_reads(self):
        with patch.object(boundary, "load_plan") as load:
            with self.assertRaisesRegex(runner.GateError, "authorization"):
                boundary.run("missing", {}, "missing")
            load.assert_not_called()

    def test_exact_plan_rejection_and_balance(self):
        plan, manifest, identity = self.setup_plan()
        for generation in (1, 2):
            calls = boundary.commands("corpus", manifest, identity, "out", generation, plan)
            self.assertEqual(len(calls), 8)
            self.assertEqual(tuple(dict.fromkeys(c[0]["id"] for c in calls)),
                             boundary.CASES[generation-1])
            self.assertEqual([c[1] for c in calls],
                             ["reference", "candidate", "candidate", "reference"] * 2)
            self.assertEqual(sum(c[0]["expected_dispatch"] is None for c in calls),
                             4 if generation == 1 else 0)
        for field, value in (("device", 1), ("desktop_screen_uuid", "0"*32),
                             ("desktop_boundary_plan_sha256", "x")):
            with self.subTest(field=field):
                bad = dict(identity, **{field: value})
                with self.assertRaises(runner.GateError):
                    boundary.commands("corpus", manifest, bad, "out", 1, plan)
        plan["generations"][0]["cases"][0]["macro_order"] = [0, 0]
        with self.assertRaises(runner.GateError):
            boundary.commands("corpus", manifest, identity, "out", 1, plan)

    def simulate(self, root, failure_at=None, expire_after_gen1=False):
        plan, manifest, identity = self.setup_plan()
        count, clock = [0], [0.]
        def invoke(argv, output, size, budget, deadline):
            budget.reserve()
            count[0] += 1
            if count[0] == failure_at:
                raise runner.GateError("injected target failure")
            output.parent.mkdir()
            if expire_after_gen1 and count[0] == 8:
                clock[0] = 421.
            if size == 0:
                return dict(status="rejected", launches=0), b""
            fmt, width, outputs, rows, rw, cap, device = map(int, argv[4:11])
            dispatch = fixtures.dispatch(width, rows, cap)
            data = struct.pack("<f", 1.) * (size//4)
            output.write_bytes(data)
            raw = dict(status="ok", launches=1, macro=0 if "ref" in argv[0] else 1,
                       float_path=True, packed=True, runtime_nr=dispatch["runtime_nr"],
                       template_nr=dispatch["template_nr"], shared=dispatch["dynamic_shared_bytes"],
                       requested_cap=cap, queried_cap=101376, grid=[2, len(dispatch["live_rows"])],
                       threads=256, device=device, launch_error_checked=True, synchronized=True)
            return raw, data
        with ExitStack() as stack:
            stack.enter_context(patch.object(boundary, "load_plan", return_value=plan))
            stack.enter_context(patch.object(runner, "check_identity"))
            stack.enter_context(patch.object(runner, "verified_corpus", return_value=manifest))
            stack.enter_context(patch.object(runner, "check_inputs"))
            stack.enter_context(patch.object(boundary, "invoke", side_effect=invoke))
            stack.enter_context(patch.object(boundary.time, "monotonic", side_effect=lambda: clock[0]))
            if failure_at is not None or expire_after_gen1:
                with self.assertRaises(runner.GateError):
                    boundary.run("corpus", identity, root, authorized=True)
            else:
                boundary.run("corpus", identity, root, authorized=True)
        return count[0], json.loads((root / "result.json").read_text())

    def test_two_generations_cpu_simulation_and_failure_blocks_next(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            count, receipt = self.simulate(root / "ok")
            self.assertEqual(count, 16)
            self.assertTrue(receipt["passed"])
            self.assertEqual([g["starts"] for g in receipt["generations"]], [8, 8])
            self.assertEqual(sum(p.get("rejected_without_launch", False)
                                 for g in receipt["generations"] for p in g["pairs"]), 2)
            count, receipt = self.simulate(root / "failed", failure_at=3)
            self.assertEqual(count, 3)
            self.assertFalse(receipt["passed"])
            self.assertEqual(len(receipt["generations"]), 1)
            self.assertFalse(receipt["generations"][0]["passed"])
            count, receipt = self.simulate(root / "expired", expire_after_gen1=True)
            self.assertEqual(count, 8)
            self.assertFalse(receipt["passed"])
            self.assertEqual(len(receipt["generations"]), 1)

    @unittest.skipUnless(sys.platform == "win32", "CPU MSVC and real Windows Job checks")
    def test_native_guard_and_rejection_transport_CPU_only(self):
        setup = Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-msvc\setup_x64.cmd")
        if not setup.is_file():
            self.skipTest("local MSVC helper unavailable")
        tests = Path(__file__).resolve().parent
        main = (tests / "dory_nr4_desktop_boundary_worker.cu").read_text().split("#undef main", 1)[1]
        uuid = ",".join("0x"+transport.UUID[i:i+2] for i in range(0, 32, 2))
        prefix = ('#include <cstdio>\n#include <cstring>\n#include "dory_nr4_request.h"\n'
                  'struct cudaDeviceProp{int major,minor;struct{char bytes[16];}uuid;};\n'
                  'const int cudaSuccess=0;int queries=0;\n'
                  'int cudaGetDeviceProperties(cudaDeviceProp*p,int){++queries;p->major=12;p->minor=0;'
                  f'unsigned char u[16]={{{uuid}}};std::memcpy(p->uuid.bytes,u,16);return 0;}}\n'
                  'int dory_nr4_prepared_device_case(const Nr4Request*r){'
                  'if(r->cap==2319)return queries?99:97;return 98;}\n')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, exe = root / "guard.cpp", root / "guard.exe"
            source.write_text(prefix+main)
            helper = root / "helper.cpp"
            helper.write_text('#include <cstdio>\n#include <cstring>\n#include <windows.h>\n'
                              'int main(int n,char**v){if(n==2){Sleep(30000);return 0;}'
                              'if(n!=14)return 2;'
                              'if(!std::strcmp(v[11],"hang")){char cmd[2048]={};'
                              'std::snprintf(cmd,sizeof(cmd),"\\"%s\\" --sleep",v[0]);'
                              'STARTUPINFOA si={};si.cb=sizeof(si);PROCESS_INFORMATION pi={};'
                              'if(!CreateProcessA(nullptr,cmd,nullptr,nullptr,TRUE,CREATE_NO_WINDOW,'
                              'nullptr,nullptr,&si,&pi))return 7;'
                              'FILE*f=nullptr;if(fopen_s(&f,v[13],"wb")||!f)return 8;'
                              'DWORD pids[2]={GetCurrentProcessId(),pi.dwProcessId};'
                              'fwrite(pids,sizeof(pids),1,f);fclose(f);'
                              'CloseHandle(pi.hProcess);CloseHandle(pi.hThread);Sleep(30000);return 0;}'
                              'bool reject=!std::strcmp(v[9],"2319");'
                              'if(!reject||!std::strcmp(v[11],"write")){FILE*f=nullptr;'
                              'if(fopen_s(&f,v[13],"wb")||!f)return 3;'
                              'if(!reject){float x=1;fwrite(&x,4,1,f);}fclose(f);}'
                              'puts(reject?"{\\"status\\":\\"rejected\\",\\"launches\\":0}":'
                              '"{\\"status\\":\\"cpu_test\\"}");return 0;}\n')
            cmd = root / "build.cmd"
            cmd.write_text(f'@echo off\ncall "{setup}"\n'
                           f'cl /nologo /W3 /WX /I"{tests}" "{source}" /Fe:"{exe}"\n'
                           'if errorlevel 1 exit /b 1\n'
                           f'cl /nologo /W3 /WX "{helper}" /Fe:"{root / "helper.exe"}"\n'
                           'exit /b %errorlevel%\n')
            build = subprocess.run(["cmd", "/d", "/c", str(cmd)], cwd=root,
                                   capture_output=True, timeout=30,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(build.returncode, 0, build.stdout.decode(errors="replace"))
            def args(fmt, cap):
                return [transport.SWITCH, transport.UUID, "--case", str(fmt),
                        "512", "9", "8", "88" if fmt == 113 else "105",
                        str(cap), "0", "w", "x", "y"]
            def guard(argv):
                return subprocess.run([str(exe), *argv], capture_output=True, timeout=3,
                                      creationflags=subprocess.CREATE_NO_WINDOW).returncode
            for fmt in (113, 114):
                for cap in (2319, 2320, 9279, 9280):
                    with self.subTest(format=fmt, cap=cap):
                        self.assertEqual(guard(args(fmt, cap)), 97 if cap == 2319 else 98)
                for index, value, code in ((0, "--wrong", 2), (1, "g"*32, 2),
                                           (1, "0"*32, 4), (4, "7", 2),
                                           (8, "2321", 2), (9, "1", 2)):
                    changed = args(fmt, 2320)
                    changed[index] = value
                    self.assertEqual(guard(changed), code)
            for name, cap, size, weights, expected_error in (
                    ("reject", 2319, 0, "w", False), ("launch", 2320, 4, "w", False),
                    ("unexpected_output", 2319, 0, "write", True),
                    ("unexpected_rejection", 2319, 4, "w", True)):
                argv = [str(root / "helper.exe"), *args(113, cap)]
                argv[11], argv[13] = weights, str(root / name / "output.f32")
                budget = transport.Budget()
                if expected_error:
                    with self.assertRaises(runner.GateError):
                        boundary.invoke(argv, Path(argv[-1]), size, budget, time.monotonic()+10)
                    self.assertTrue(budget.failed)
                    with self.assertRaises(runner.GateError):
                        budget.reserve()
                else:
                    raw, data = boundary.invoke(argv, Path(argv[-1]), size, budget,
                                                time.monotonic()+10)
                    self.assertEqual(len(data), size)
                    self.assertEqual(Path(argv[-1]).exists(), size > 0)
            budget = transport.Budget()
            with patch.object(boundary.subprocess, "Popen") as spawn:
                with self.assertRaisesRegex(runner.GateError, "campaign expired"):
                    boundary.invoke(argv, Path(argv[-1]), 0, budget, time.monotonic()-1)
                spawn.assert_not_called()
                self.assertEqual(budget.starts, 0)
            argv[11], argv[13] = "hang", str(root / "timeout" / "output.f32")
            budget = transport.Budget()
            budget.deadline = time.monotonic() + 2
            with self.assertRaises(TimeoutError):
                boundary.invoke(argv, Path(argv[-1]), 8, budget, time.monotonic()+10)
            self.assertTrue(budget.failed)
            pids = struct.unpack("<2I", Path(argv[-1]).read_bytes())
            # Query owned CPU helper handles only; retained PIDs may still exist
            # briefly, but any opened process handle must already be signaled.
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            for pid in pids:
                handle = kernel.OpenProcess(0x100000, False, pid)
                if handle:
                    try:
                        self.assertEqual(kernel.WaitForSingleObject(handle, 1000), 0)
                    finally:
                        kernel.CloseHandle(handle)
