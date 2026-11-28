from contextlib import ExitStack
import copy
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import dory_nr4_profile_residual as campaign
from tools import dory_nr4_desktop_screen as transport
from tools import dory_nr4_g1_runner as runner
from tools import dory_nr4_g1_fixtures as fixtures


class ProfileResidualTests(unittest.TestCase):
    def setup_plan(self):
        plan, cases = campaign.load_plan(), []
        seen = campaign.completed(plan)
        for index, source in enumerate(fixtures.cases()):
            case = dict(source, id=f"NR4-G1-{index:03d}")
            case["row_words"] = (case["width"]//256 *
                                 (176 if case["format"] == 113 else 210)+3)//4
            case.update(output_bytes=4*case["rows"]*case["outputs"],
                        expected_dispatch=fixtures.dispatch(case["width"], case["rows"], case["shared_cap"]),
                        files={"weights.u32le": {"path": "w", "sha256": "a"},
                               "activations.f32le": {"path": "x", "sha256": "b"}})
            cases.append(case)
        identity = dict(kind="cuda_fixture_worker", device=0, desktop_screen_uuid=transport.UUID,
                        profile_residual_plan_sha256=campaign.PLAN_SHA,
                        manifest_sha256=plan["manifest_sha256"],
                        reference={"path": "ref.exe", "sha256": "a", "macro": 0},
                        candidate={"path": "cand.exe", "sha256": "b", "macro": 1})
        return plan, seen, {"cases": cases}, identity

    def test_default_deny_before_reads(self):
        with patch.object(campaign, "load_plan") as load:
            with self.assertRaisesRegex(runner.GateError, "execution instruction"):
                campaign.run("missing", {}, "missing")
            load.assert_not_called()

    def test_exact_residual_balanced_complete_partition(self):
        plan, seen, manifest, identity = self.setup_plan()
        calls = campaign.commands("corpus", manifest, identity, "out", plan, seen)
        self.assertEqual(len(calls), 22)
        ids = [c[0]["id"] for g in calls for c in g[::2]]
        self.assertEqual(len(ids), 88)
        self.assertEqual(len(set(ids)), 88)
        self.assertFalse(set(ids)&seen)
        self.assertEqual(len(set(ids)|seen), 128)
        self.assertEqual(sum(c[0]["output_bytes"] for g in calls for c in g[::2]), 9740)
        self.assertTrue(all(c[0]["expected_dispatch"] is not None for g in calls for c in g))
        self.assertTrue(all([c[1] for c in g] ==
                            ["reference", "candidate", "candidate", "reference"]*2 for g in calls))

    def test_scope_drift_denied_before_spawn(self):
        for kind in ("uuid", "missing_case", "order", "dispatch", "geometry"):
            plan, seen, manifest, identity = self.setup_plan()
            selected = next(c for c in manifest["cases"] if c["id"] not in seen)
            if kind == "uuid":
                identity["desktop_screen_uuid"] = "0"*32
            elif kind == "missing_case":
                manifest["cases"].remove(selected)
            elif kind == "order":
                plan["macro_orders_each_generation"][0] = [0, 0]
            elif kind == "dispatch":
                selected["expected_dispatch"]["runtime_nr"] = 4
            else:
                selected["output_bytes"] = 289
            with self.subTest(kind=kind), self.assertRaises(runner.GateError):
                campaign.commands("corpus", manifest, identity, "out", plan, seen)

    def simulate(self, out, failure_at=None, expire=False):
        plan, seen, manifest, identity = self.setup_plan()
        count, clock = [0], [0.]
        def invoke(argv, output, size, budget, deadline):
            budget.reserve()
            count[0] += 1
            if count[0] == failure_at:
                raise runner.GateError("injected profile failure")
            output.parent.mkdir()
            if expire and count[0] == 8:
                clock[0] = 4201.
            fmt, width, outputs, rows, rw, cap, device = map(int, argv[4:11])
            d = fixtures.dispatch(width, rows, cap)
            data = struct.pack("<f", 1.)*(size//4)
            output.write_bytes(data)
            return dict(status="ok", launches=1, macro=0 if "ref" in argv[0] else 1,
                        float_path=True, packed=True, runtime_nr=d["runtime_nr"],
                        template_nr=d["template_nr"], shared=d["dynamic_shared_bytes"],
                        requested_cap=cap, queried_cap=101376, grid=[(outputs+7)//8,len(d["live_rows"])],
                        threads=256, device=device, launch_error_checked=True, synchronized=True), data
        with ExitStack() as stack:
            stack.enter_context(patch.object(campaign, "load_plan", return_value=plan))
            stack.enter_context(patch.object(runner, "check_identity"))
            stack.enter_context(patch.object(runner, "verified_corpus", return_value=manifest))
            stack.enter_context(patch.object(runner, "check_inputs"))
            stack.enter_context(patch.object(campaign.boundary, "invoke", side_effect=invoke))
            stack.enter_context(patch.object(campaign.time, "monotonic", side_effect=lambda: clock[0]))
            if failure_at is not None or expire:
                with self.assertRaises(runner.GateError):
                    campaign.run("corpus", identity, out, authorized=True)
            else:
                campaign.run("corpus", identity, out, authorized=True)
        return count[0], json.loads((out/"result.json").read_text())

    def test_CPU_campaign_fail_stop_and_deadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            count, receipt = self.simulate(root/"ok")
            self.assertEqual(count, 176)
            self.assertTrue(receipt["passed"])
            self.assertEqual([g["starts"] for g in receipt["generations"]], [8]*22)
            for failure in (3, 89, 175):
                count, receipt = self.simulate(root/f"fail{failure}", failure_at=failure)
                self.assertEqual(count, failure)
                self.assertFalse(receipt["passed"])
                self.assertEqual(len(receipt["generations"]), (failure-1)//8+1)
                self.assertFalse(receipt["generations"][-1]["passed"])
            count, receipt = self.simulate(root/"expired", expire=True)
            self.assertEqual(count, 8)
            self.assertEqual(len(receipt["generations"]), 1)
            self.assertFalse(receipt["passed"])

    @unittest.skipUnless(sys.platform == "win32", "MSVC CPU-only guard checks")
    def test_native_guard_exact_128_case_partition_CPU_stubs(self):
        setup = Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-msvc\setup_x64.cmd")
        if not setup.is_file():
            self.skipTest("local MSVC helper unavailable")
        tests = Path(__file__).resolve().parent
        main = (tests/"dory_nr4_desktop_profile_worker.cu").read_text().split("#undef main", 1)[1]
        uuid = ",".join("0x"+transport.UUID[i:i+2] for i in range(0,32,2))
        prefix = ('#include <cstdio>\n#include <cstring>\n#include "dory_nr4_request.h"\n'
                  'struct cudaDeviceProp{int major,minor;struct{char bytes[16];}uuid;};\n'
                  'const int cudaSuccess=0;\n'
                  'int cudaGetDeviceProperties(cudaDeviceProp*p,int){p->major=12;p->minor=0;'
                  f'unsigned char u[16]={{{uuid}}};std::memcpy(p->uuid.bytes,u,16);return 0;}}\n'
                  'int dory_nr4_prepared_device_case(const Nr4Request*){return 98;}\n')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, exe = root/"guard.cpp", root/"guard.exe"
            source.write_text(prefix+main)
            cmd = root/"build.cmd"
            cmd.write_text(f'@echo off\ncall "{setup}"\n'
                           f'cl /nologo /W3 /WX /I"{tests}" "{source}" /Fe:"{exe}"\n'
                           'exit /b %errorlevel%\n')
            build = subprocess.run(["cmd","/d","/c",str(cmd)],cwd=root,capture_output=True,
                                   timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(build.returncode,0,build.stdout.decode(errors="replace"))
            def run(args):
                return subprocess.run([str(exe),*args],capture_output=True,timeout=3,
                                      creationflags=subprocess.CREATE_NO_WINDOW).returncode
            plan, seen, manifest, identity = self.setup_plan()
            for case in manifest["cases"]:
                args = [transport.SWITCH,transport.UUID,"--case",
                        *[str(case[k]) for k in ("format","width","outputs","rows","row_words","shared_cap")],
                        "0","w","x","y"]
                with self.subTest(case=case["id"]):
                    self.assertEqual(run(args),2 if case["id"] in seen else 98)
            valid = [transport.SWITCH,transport.UUID,"--case","113","256","7","1","44","101376","0","w","x","y"]
            for index,value,expected in ((0,"--wrong",2),(1,"g"*32,2),(1,"0"*32,4),
                                          (5,"9",2),(8,"101375",2),(9,"1",2)):
                changed=valid.copy()
                changed[index]=value
                self.assertEqual(run(changed),expected)
