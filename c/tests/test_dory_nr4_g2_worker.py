import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from tools import dory_nr4_performance_protocol as protocol
from tools import dory_nr4_g2_runner as campaign
from tools import dory_nr4_g1_runner as runner


@unittest.skipUnless(sys.platform == "win32", "MSVC CPU-only worker")
class G2WorkerTests(unittest.TestCase):
    def test_actual_worker_CPU_stub_success_failures_and_cleanup(self):
        setup = Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-msvc\setup_x64.cmd")
        if not setup.exists():
            self.skipTest("MSVC helper unavailable")
        tests = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"cuda.h").write_bytes((tests/"nr4_g2_cpu_cuda_stub.h").read_bytes())
            # Include actual source; counters demonstrate malformed/input gates before CUDA.
            (root/"test.cpp").write_text(
                '#define main actual_worker_main\n'
                f'#include "{(tests/"dory_nr4_g2_worker.cpp").as_posix()}"\n'
                '#undef main\n'
                'int main(int argc,char **argv){int r=actual_worker_main(argc,argv);'
                'fprintf(stderr,"COUNTERS %u %u %u\\n",init_count,launch_count,cleanup_count);return r;}\n')
            (root/"build.cmd").write_text(
                f'@echo off\ncall "{setup}"\ncl /nologo /O2 /std:c++17 /EHsc /W3 /WX '
                f'/I"{root}" "{root/"test.cpp"}" /Fe:"{root/"test.exe"}"\n'
                'if errorlevel 1 exit /b 1\n'
                f'cl /nologo /O2 /std:c++17 /EHsc /W3 /WX /I"{root}" '
                f'"{tests/"dory_nr4_g2_worker.cpp"}" /Fe:"{root/"plain.exe"}"\nexit /b %errorlevel%\n')
            build = subprocess.run(["cmd","/d","/c",str(root/"build.cmd")],cwd=root,
                                   capture_output=True,timeout=30,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(build.returncode,0,build.stdout.decode(errors="replace"))
            spec = next(s for s in protocol.make_plan()["shapes"] if s["id"]=="P0")
            (root/"w").write_bytes(b"\0"*spec["weight_bytes"])
            (root/"x").write_bytes(b"\0"*(4*spec["width"]*spec["rows"]))
            (root/"s").write_bytes(bytes(ord("0") if q["orientation"]=="ABBA" else ord("1")
                                        for q in spec["schedule"]))
            command = [str(root/"test.exe"),"--nr4-desktop-paired-v1",
                       "e3bed67bbc9d6ec037abb5378f81681a","P0","reference.cubin","candidate.cubin",
                       str(root/"w"),str(root/"x"),str(root/"s"),str(root/"out")]
            def run(mode=0, args=None):
                return subprocess.run(args or command,cwd=root,capture_output=True,timeout=10,
                                      env=dict(os.environ,NR4_CPU_STUB_MODE=str(mode)),
                                      creationflags=subprocess.CREATE_NO_WINDOW)
            valid = run()
            self.assertEqual(valid.returncode,0,valid.stderr.decode())
            rows = [json.loads(x)for x in valid.stdout.splitlines()]
            self.assertEqual(rows[0]["kind"],"identity")
            self.assertEqual(len([r for r in rows if r["kind"]=="quartet"]),24)
            self.assertEqual(rows[-1]["launch_calls"],24642)
            self.assertIn(b"COUNTERS 1 24642 9",valid.stderr)
            output = (root/"out").read_bytes()
            half = len(output)//2
            self.assertEqual(output[:half],output[half:])
            self.assertEqual(half,4*spec["rows"]*spec["outputs"])
            for mode, reason in ((1,"batch timer bound"),(5,"large-O parity"),
                                 (6,"nonfinite/unwritten"),(7,"resources/binary"),(8,"UUID")):
                with self.subTest(mode=mode):
                    failed = run(mode)
                    self.assertNotEqual(failed.returncode,0)
                    self.assertIn(reason.encode(),failed.stderr)
                    self.assertNotIn(b'"kind":"quartet"',failed.stdout)
            stopped = run(2)
            self.assertEqual(stopped.returncode,0)
            self.assertIn(b'"decision":"INVALID_NOISE"',stopped.stdout)
            self.assertEqual(len([r for r in stopped.stdout.splitlines()
                                  if b'"kind":"quartet"' in r]),1)
            self.assertNotEqual(run(4).returncode,0,"cleanup failure must invalidate success")
            denied = run(args=command[:-1])
            self.assertEqual(denied.returncode,2)
            self.assertIn(b"COUNTERS 0 0 0",denied.stderr)
            bad_input = command.copy();bad_input[6]=str(root/"missing")
            denied = run(args=bad_input)
            self.assertNotEqual(denied.returncode,0)
            self.assertIn(b"COUNTERS 0 0 0",denied.stderr)
            # Exercise actual nonce/Job/file transport with CPU-stubbed native main.
            (root/"reference.cubin").write_bytes(b"reference")
            (root/"candidate.cubin").write_bytes(b"candidate")
            argv=command.copy()
            argv[0]=str(root/"plain.exe")
            argv[4:6]=[str(root/"reference.cubin"),str(root/"candidate.cubin")]
            argv[9]=str(root/"contained/outputs.f32")
            with patch.dict(os.environ,NR4_CPU_STUB_MODE="0"):
                rows,data=campaign.invoke(argv,root/"contained",time.monotonic()+10)
            self.assertEqual(campaign.normalize(spec,rows,data)["decision"],"INCONCLUSIVE")
            argv[9]=str(root/"expired/outputs.f32")
            with patch.dict(os.environ,NR4_CPU_STUB_MODE="10"), \
                    self.assertRaisesRegex(runner.GateError,"timeout"):
                campaign.invoke(argv,root/"expired",time.monotonic()+.6)
            # Owned stdout/stderr handles must have been released even on timeout.
            for name in ("stdout.private","stderr.private"):
                p=root/"expired"/name
                p.rename(p.with_suffix(".released"))
