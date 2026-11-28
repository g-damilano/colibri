import json
import copy
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from tools import dory_nr4_rr_noise_protocol as protocol
from tools import dory_nr4_rr_runner as campaign
from tools import dory_nr4_g1_runner as gates


@unittest.skipUnless(sys.platform == "win32","MSVC CPU-only native worker")
class RRWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.setup = Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-msvc\setup_x64.cmd")
        if not cls.setup.exists():
            raise unittest.SkipTest("local MSVC helper unavailable")
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        tests = Path(__file__).resolve().parent
        (cls.root/"cuda.h").write_bytes((tests/"nr4_rr_cpu_cuda_stub.h").read_bytes())
        (cls.root/"nr4_g2_cpu_cuda_stub.h").write_bytes((tests/"nr4_g2_cpu_cuda_stub.h").read_bytes())
        # Compile actual source,with counters and CPU-only output injection.
        (cls.root/"test.cpp").write_text(
            '#define main actual_worker_main\n'
            f'#include "{(tests/"dory_nr4_rr_worker.cpp").as_posix()}"\n'
            '#undef main\n'
            'int main(int argc,char **argv){std::vector<unsigned char> data;'
            'if(argc==10){try{data=read_exact(argv[8],20480);rr_expected=data.data();}catch(...) {}}'
            'int result=actual_worker_main(argc,argv);'
            'if(stub_mode()==20 || result)fprintf(stderr,"COUNTERS %u %u %u %u\\n",'
            'init_count,launch_count,rr_module_loads,cleanup_count);'
            'return result;}\n')
        (cls.root/"build.cmd").write_text(
            f'@echo off\ncall "{cls.setup}"\n'
            f'cl /nologo /O2 /std:c++17 /EHsc /W3 /WX /I"{cls.root}" '
            f'"{cls.root/"test.cpp"}" /Fe:"{cls.root/"worker.exe"}"\nexit /b %errorlevel%\n')
        built = subprocess.run(["cmd","/d","/c",str(cls.root/"build.cmd")],cwd=cls.root,capture_output=True,
                               timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        if built.returncode:
            cls.temp.cleanup()
            raise AssertionError(built.stdout.decode(errors="replace"))
        (cls.root/"weights").write_bytes(b"\0"*campaign.WN)
        (cls.root/"activations").write_bytes(b"\0"*campaign.XN)
        (cls.root/"reference.cubin").write_bytes(b"CPU-only module")
        (cls.root/"pair").write_bytes(struct.pack("<f",1.)*(2*campaign.YN//4))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def command(self,spec,name):
        schedule = self.root/f"{name}-schedule"
        schedule.write_bytes(bytes(ord("0") if q["orientation"] == "ABBA" else ord("1")
                                   for q in spec["schedule"]))
        return [str(self.root/"worker.exe"),campaign.SWITCH,campaign.transport.UUID,spec["id"],
                str(self.root/"reference.cubin"),str(self.root/"weights"),str(self.root/"activations"),
                str(schedule),str(self.root/"pair"),str(self.root/f"{name}-output")]

    def run_native(self,command,mode=0):
        return subprocess.run(command,cwd=self.root,capture_output=True,timeout=10,
                              env=dict(os.environ,NR4_CPU_STUB_MODE=str(mode)),
                              creationflags=subprocess.CREATE_NO_WINDOW)

    def test_all_four_exact_counts_single_module_retained_parity_and_guard(self):
        for spec in protocol.make_plan()["workers"]:
            command = self.command(spec,spec["id"])
            result = self.run_native(command,20)
            self.assertEqual(result.returncode,0,result.stderr.decode())
            rows = [json.loads(line) for line in result.stdout.splitlines()]
            record,summary = campaign.normalize(spec,rows,Path(command[9]).read_bytes(),
                                                (self.root/"pair").read_bytes(),1.)
            self.assertEqual(summary["decision"],"STABLE_REFERENCE_BLOCK")
            self.assertEqual(record["launch_calls"],spec["max_launch_calls"])
            self.assertIn(f"COUNTERS 1 {spec['max_launch_calls']} 1 8".encode(),result.stderr)
            self.assertEqual(rows[0]["module_count"],1)
            self.assertEqual(rows[0]["owned_bytes"],150577152)
            self.assertEqual(len(record["warmup"]),len(spec["warmup_chunks"]))
            self.assertEqual(len(record["quartets"]),12)
            self.assertFalse(summary["candidate_timing_allowed"])

    def test_safety_failures_exit_without_any_quartet(self):
        spec = protocol.make_plan()["workers"][0]
        command = self.command(spec,"fail")
        for mode,reason in ((5,"retained reference parity"),(6,"nonfinite/unwritten"),
                            (7,"resources/binary"),(8,"UUID"),(11,"guard overwritten"),
                            (12,"batch timer bound"),(13,"batch timer bound"),
                            (15,"CC/cap/L2"),(16,"allocation budget")):
            with self.subTest(mode=mode):
                result = self.run_native(command,mode)
                self.assertNotEqual(result.returncode,0)
                self.assertIn(reason.encode(),result.stderr)
                self.assertNotIn(b'"kind":"quartet"',result.stdout)
                if mode in (5,6,11):
                    self.assertIn(b"COUNTERS 1 1 1 8",result.stderr,
                                  "retained parity/guard failures must precede all warmup")
        self.assertNotEqual(self.run_native(command,4).returncode,0,"cleanup must invalidate success")

    def test_scope_and_schedule_gates_precede_explicit_CUDA(self):
        spec = protocol.make_plan()["workers"][0]
        command = self.command(spec,"deny")
        for index,value in ((1,"--paired"),(2,"0"*32),(3,"RR-5")):
            args = command.copy();args[index] = value
            result = self.run_native(args,20)
            self.assertEqual(result.returncode,2)
            self.assertIn(b"COUNTERS 0 0 0 0",result.stderr)
        Path(command[7]).write_bytes(b"0"*12)
        result = self.run_native(command,20)
        self.assertNotEqual(result.returncode,0)
        self.assertIn(b"COUNTERS 0 0 0 0",result.stderr)
        command = self.command(spec,"truncated-retained")
        bad = self.root/"truncated-pair";bad.write_bytes(b"bad")
        command[8] = str(bad)
        result = self.run_native(command,20)
        self.assertNotEqual(result.returncode,0)
        self.assertIn(b"COUNTERS 0 0 0 0",result.stderr)
        command = self.command(spec,"truncated-schedule")
        Path(command[7]).write_bytes(b"0")
        result = self.run_native(command,20)
        self.assertNotEqual(result.returncode,0)
        self.assertIn(b"COUNTERS 0 0 0 0",result.stderr)

    def test_noisy_reference_quartets_are_all_retained_without_candidate(self):
        spec = protocol.make_plan()["workers"][0]
        command = self.command(spec,"noise")
        result = self.run_native(command,2)
        self.assertEqual(result.returncode,0,result.stderr.decode())
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        record,summary = campaign.normalize(spec,rows,Path(command[9]).read_bytes(),
                                            (self.root/"pair").read_bytes(),1.)
        self.assertEqual(summary["decision"],"NOISY_REFERENCE_BLOCK")
        self.assertEqual(len(record["quartets"]),12)
        self.assertEqual(record["timed_candidate_launches"],0)
        self.assertFalse(summary["candidate_timing_allowed"])

    def test_actual_Job_transport_with_hash_valid_reference_asset_and_timeout(self):
        archive = Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-nr4-g2-driver-v1")
        receipt = archive/"assets-v3/assets.private.json"
        if not receipt.exists():
            self.skipTest("retained offline reference asset unavailable")
        module = json.loads(receipt.read_text())["modes"][0]["module"]["path"]
        pair = archive/"run/N1/outputs.f32"
        spec = protocol.make_plan()["workers"][0]
        command = self.command(spec,"job")
        command[4],command[8] = module,str(pair)
        directory = self.root/"job"
        command[9] = str(directory/"output.f32")
        with patch.dict(os.environ,NR4_CPU_STUB_MODE="0"):
            rows,data,seconds = campaign.invoke(command,directory,time.monotonic()+10)
        _,summary = campaign.normalize(spec,rows,data,pair.read_bytes(),seconds)
        self.assertEqual(summary["decision"],"STABLE_REFERENCE_BLOCK")
        self.assertTrue(summary["comparison"]["bitwise_equal"])
        directory = self.root/"timeout"
        command[9] = str(directory/"output.f32")
        with patch.dict(os.environ,NR4_CPU_STUB_MODE="10"),self.assertRaisesRegex(gates.GateError,"timeout"):
            campaign.invoke(command,directory,time.monotonic()+.6)
        for name in ("stdout.private","stderr.private"):
            path = directory/name
            path.rename(path.with_suffix(".released"))

    def test_real_retained_reference_identity_and_all_input_schedule_bindings(self):
        archive = Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-nr4-g2-driver-v1")
        receipt_path = archive/"assets-v3/assets.private.json"
        if not receipt_path.exists():
            self.skipTest("retained offline reference identity unavailable")
        receipt = json.loads(receipt_path.read_text())
        module = receipt["modes"][0]["module"]
        sass = next(p for p in (archive/"assets-v3").glob("mode0-file*-sass/stdout.private")
                    if gates.digest(p)==module["sass_sha256"])
        resources = Path(str(sass).replace("-sass","-resources"))
        manifest_path = archive/"inputs/inputs.private.json"
        manifest = json.loads(manifest_path.read_text())["N1"]
        schedules = {}
        for spec in protocol.make_plan()["workers"]:
            schedules[spec["id"]] = self.command(spec,f"identity-{spec['id']}")[7]
        identity = dict(kind="nr4_rr_reference_worker",plan_sha256=campaign.PLAN_SHA,
                        module_allowlist=["reference"],
                        policy="approved_desktop_coexistence_no_exclusivity_claim",
                        authorization="I approve that you continue working.",
                        worker=str(self.root/"worker.exe"),cubin=module["path"],
                        sass=str(sass),resources=str(resources),assets_receipt=str(receipt_path),
                        input_manifest=str(manifest_path),retained_pair=str(archive/"run/N1/outputs.f32"),
                        weights=manifest["weights"]["path"],activations=manifest["activations"]["path"],
                        schedules=schedules)
        paths = [identity[k] for k in ("worker","cubin","sass","resources","assets_receipt",
                                      "input_manifest","retained_pair","weights","activations")]
        paths += list(schedules.values())
        paths += [str((protocol.ROOT/n).resolve()) for n in
                  ("c/tests/dory_nr4_rr_worker.cpp","c/tests/dory_nr4_rr_contract.h",
                   "c/tools/dory_nr4_rr_runner.py","c/tools/dory_nr4_rr_noise_protocol.py")]
        identity["files"] = {p:gates.digest(p) for p in paths}
        self.assertEqual(campaign.verify(identity),protocol.make_plan())
        with patch.object(campaign,"invoke") as invoke:
            prepared = campaign.prepare_identity(archive,self.root/"worker.exe",self.root/"prepared")
            self.assertEqual(campaign.verify(prepared),protocol.make_plan())
            self.assertEqual(list(prepared["module_allowlist"]),["reference"])
            self.assertEqual(len(prepared["schedules"]),4)
            invoke.assert_not_called()
            with self.assertRaises(FileExistsError):
                campaign.prepare_identity(archive,self.root/"worker.exe",self.root/"prepared")
        for kind in ("candidate","missing_source","hashdrift","schedule","authority"):
            bad = copy.deepcopy(identity)
            if kind=="candidate":
                p=receipt["modes"][1]["module"]["path"]
                bad["files"][p]=gates.digest(p)
            elif kind=="missing_source":
                bad["files"].pop(str((protocol.ROOT/"c/tools/dory_nr4_rr_runner.py").resolve()))
            elif kind=="hashdrift":bad["files"][bad["worker"]]="0"*64
            elif kind=="schedule":bad["schedules"]["RR-1"]=bad["schedules"]["RR-2"]
            else:bad["authorization"]="not approved"
            with self.subTest(kind=kind),self.assertRaises(gates.GateError):
                campaign.verify(bad)
