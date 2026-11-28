import copy
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from tools import dory_tokenizer_qpc as recorder


def synthetic(spec,noisy=False):
    count,size=(22,125) if spec["case"]=="short" else (1047,5108)
    rows=[dict(kind="identity",worker=spec["id"],case=spec["case"],module="reference",
        input_bytes=size,token_count=count,capacity=size+64,warmup_encodes=8,qpc_frequency=10000000,
        qpc_calibration_reads=1025,qpc_min_positive_ticks=1,qpc_last_before_batches=1033,
        ids_match=True,guards_ok=True)]
    tick=1034;total=0.
    for q,s in enumerate(spec["schedule"]):
        for b in range(4):
            delta=10500 if noisy and b in (1,2) else 10000
            rows.append(dict(s,kind="batch",quartet=q,batch=b,encodes=64,begin_ticks=tick,
                             end_ticks=tick+delta,ids_match=True,guards_ok=True))
            tick+=delta+3;total+=delta/10000000
        if noisy:break
    if noisy:rows.append(dict(kind="stop",decision="INVALID_REFERENCE_NOISE"))
    n=4 if noisy else 32
    rows.append(dict(kind="end",module="reference",encodes=8+64*n,batches=n,quartets=n//4,
                     candidate_encodes=0,measured_seconds=total))
    return rows


class RecorderTests(unittest.TestCase):
    def test_default_deny_before_identity_access(self):
        with patch.object(recorder,"verify") as verify,self.assertRaisesRegex(ValueError,"release"):
            recorder.run({},"missing")
        verify.assert_not_called()

    def test_schema_clock_order_noise_stop_and_accounting(self):
        spec=recorder.plan()["workers"][0]
        result=recorder.normalize(spec,synthetic(spec))
        self.assertEqual(result["decision"],"VALID_REFERENCE_BLOCK")
        self.assertEqual(result["encodes"],2056)
        self.assertAlmostEqual(result["ms_per_encode_median"],1/64)
        self.assertFalse(result["candidate_timing_allowed"])
        self.assertEqual(recorder.normalize(spec,synthetic(spec,True))["decision"],"INVALID_REFERENCE_NOISE")
        for kind in ("frequency","granularity","backwards","IDs","guard","module","schedule",
                     "counter","candidate","timer","drop","early_stop","float_counter","fake_boolean"):
            rows=synthetic(spec)
            if kind=="frequency":rows[0]["qpc_frequency"]=0
            elif kind=="granularity":rows[0]["qpc_min_positive_ticks"]=11
            elif kind=="backwards":rows[2]["begin_ticks"]=1
            elif kind=="IDs":rows[1]["ids_match"]=False
            elif kind=="guard":rows[1]["guards_ok"]=False
            elif kind=="module":rows[1]["module"]="candidate"
            elif kind=="schedule":rows[1]["quartet"]=1
            elif kind=="counter":rows[-1]["encodes"]+=1
            elif kind=="candidate":rows[-1]["candidate_encodes"]=1
            elif kind=="timer":rows[-1]["measured_seconds"]=math.nan
            elif kind=="drop":rows.pop(2)
            elif kind=="float_counter":rows[1]["encodes"]=64.
            elif kind=="fake_boolean":rows[0]["guards_ok"]=1
            else:rows.insert(-1,dict(kind="stop",decision="INVALID_REFERENCE_NOISE"))
            with self.subTest(kind=kind),self.assertRaises(ValueError):recorder.normalize(spec,rows)

    def test_nonce_fence_and_command_closed_before_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            request=Path(tmp)/"request"
            request.write_text(json.dumps(dict(nonce="expected")),encoding="utf-8")
            with patch.object(recorder.sys,"stdin") as stdin,patch.object(recorder.subprocess,"run") as run:
                stdin.buffer=io.BytesIO(b"wrong\n")
                with self.assertRaisesRegex(ValueError,"fence"):recorder.bootstrap(request)
                run.assert_not_called()
        with self.assertRaises(ValueError):recorder.validate_command(["bad"]*7,{})

    def simulate(self,root,fail=None,noise=False,expire=False):
        prep=root/"prep.json";prep.write_text("{}",encoding="utf-8")
        identity=dict(preparation=str(prep),worker="worker",schedules={
            s["id"]:"schedule" for s in recorder.plan()["workers"]})
        calls,clock=[],[0.]
        def invoke(command,directory,deadline):
            calls.append(command[2])
            if len(calls)==fail:raise ValueError("injected Job failure")
            if expire:clock[0]=181.
            return synthetic(next(w for w in recorder.plan()["workers"] if w["id"]==command[2]),noise)
        with patch.object(recorder,"verify",return_value=dict(files={"tokenizer":recorder.baseline.TOKENIZER_SHA})),\
                patch.object(recorder,"invoke",side_effect=invoke),\
                patch.object(recorder.time,"monotonic",side_effect=lambda:clock[0]):
            if fail or expire:
                with self.assertRaises(ValueError):recorder.run(identity,root/"run",authorized=True)
            else:recorder.run(identity,root/"run",authorized=True)
        return calls,json.loads((root/"run/result.json").read_text())

    def test_simulated_campaign_first_middle_final_failure_and_noise_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,options in (("ok",{}),("noise",dict(noise=True)),("expire",dict(expire=True)),
                                 ("f1",dict(fail=1)),("f2",dict(fail=2)),("f4",dict(fail=4))):
                p=root/name;p.mkdir();calls,result=self.simulate(p,**options)
                self.assertFalse(result["candidate_timing_allowed"])
                self.assertFalse(result["performance_qualified"])
                expected=options.get("fail",1 if options else 4)
                self.assertEqual(len(calls),expected)
                if not options:self.assertTrue(result["reference_controls_qualified"])
                else:self.assertFalse(result["reference_controls_qualified"])


@unittest.skipUnless(os.name=="nt","Windows CPU stub recorder")
class NativeRecorderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiler=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-tools\winlibs\mingw64\bin\gcc.exe")
        cls.archive=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-cpu-tokenizer-baseline-v2")
        if not cls.compiler.exists() or not (cls.archive/"short.ids.u32le").exists():
            raise unittest.SkipTest("qualified compiler/untimed vectors unavailable")
        cls.temp=tempfile.TemporaryDirectory();cls.root=Path(cls.temp.name)
        tests=Path(__file__).resolve().parent
        (cls.root/"windows.h").write_bytes((tests/"dory_tokenizer_qpc_fake_windows.h").read_bytes())
        # Actual recorder source,synthetic clock and encoder only.No performance data.
        source=(
            f'#include "{(tests.parent/"tok.h").as_posix()}"\n'
            '#include <process.h>\n'
            '#include <windows.h>\n'
            'static int expected_test[1047],expected_count;\n'
            'static void test_load(Tok*t,const char*p){(void)p;memset(t,0,sizeof *t);}\n'
            'static int test_encode(Tok*t,const char*x,int len,int*out,int cap){'
            '(void)t;(void)x;(void)len;(void)cap;fake_encodes++;'
            'if(fake_mode()==17 && fake_encodes==1)Sleep(3000);'
            'memcpy(out,expected_test,(size_t)expected_count*4);'
            'if((fake_mode()==13 && fake_encodes==72)||(fake_mode()==15 && fake_encodes==1))out[0]^=1;'
            'if(fake_mode()==12 && fake_encodes==72)out[-1]=0;'
            'return expected_count-((fake_mode()==14 && fake_encodes==72)?1:0);}\n'
            '#define tok_load test_load\n#define tok_encode test_encode\n#define main recorder_main\n'
            f'#include "{(tests/"dory_tokenizer_qpc.c").as_posix()}"\n'
            '#undef main\n'
            'int main(int argc,char**argv){if(argc==2){Sleep(5000);return 0;}if(argc==7){'
            'long n=0;char*d=tk_read_file(argv[5],&n);expected_count=(int)n/4;'
            'if(n>4188){free(d);return 2;}memcpy(expected_test,d,(size_t)n);free(d);'
            'd=tk_read_file(argv[6],&n);if(n==8)memcpy(fake_schedule,d,8);free(d);}'
            'int r=recorder_main(argc,argv);'
            'if(fake_mode()==19)_spawnl(_P_NOWAIT,argv[0],argv[0],"descendant",NULL);'
            'if(fake_mode()==18)fprintf(stderr,"CLOCK_CALLS %d ENCODINGS %d\\n",fake_calls,fake_encodes);'
            'return r;}\n')
        (cls.root/"test.c").write_text(source,encoding="utf-8")
        env,_=recorder.baseline.clean_environment(cls.compiler)
        built=subprocess.run([str(cls.compiler),*recorder.baseline.FLAGS,"-I"+str(cls.root),
            str(cls.root/"test.c"),"-o",str(cls.root/"stub.exe"),"-lm"],env=env,capture_output=True,
            timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        if built.returncode or built.stderr:
            cls.temp.cleanup();raise AssertionError(built.stderr.decode(errors="replace"))
        cls.env=env

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def command(self,spec,tag):
        schedule=self.root/(tag+".schedule")
        schedule.write_bytes(bytes(ord("0") if q["orientation"]=="ABBA" else ord("1") for q in spec["schedule"]))
        tokenizer=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-serve-link\tokenizer.json")
        return [str(self.root/"stub.exe"),recorder.SWITCH,spec["id"],str(tokenizer),
                str(self.archive/(spec["case"]+".utf8")),str(self.archive/(spec["case"]+".ids.u32le")),
                str(schedule)]

    def execute(self,args,mode=0):
        return subprocess.run(args,capture_output=True,timeout=5,
            env=dict(self.env,DORY_TEST_CLOCK_MODE=str(mode)),creationflags=subprocess.CREATE_NO_WINDOW)

    def test_all_four_native_workloads_with_synthetic_ticks(self):
        for spec in recorder.plan()["workers"]:
            result=self.execute(self.command(spec,spec["id"]))
            self.assertEqual(result.returncode,0,result.stderr.decode())
            rows=[json.loads(line) for line in result.stdout.splitlines()]
            summary=recorder.normalize(spec,rows)
            self.assertEqual(summary["encodes"],2056)
            self.assertEqual(summary["decision"],"VALID_REFERENCE_BLOCK")
            self.assertAlmostEqual(summary["ms_per_encode_median"],1/64)
        with self.assertRaisesRegex(ValueError,"real QPC imports"):
            recorder.qpc_imports(self.root/"stub.exe")

    def test_native_clock_timer_parity_guard_and_deadline_failures(self):
        spec=recorder.plan()["workers"][0];command=self.command(spec,"failure")
        for mode,reason in ((1,"QPC"),(2,"QPC"),(3,"QPC"),(4,"QPC"),(5,"timer"),
                            (6,"timer"),(7,"clock"),(8,"deadline"),(12,"IDs/guard"),
                            (13,"IDs/guard"),(14,"IDs/guard"),(15,"warmup")):
            with self.subTest(mode=mode):
                result=self.execute(command,mode)
                self.assertNotEqual(result.returncode,0)
                self.assertIn(reason.encode(),result.stderr)
                self.assertNotIn(b'"kind":"end"',result.stdout)
        for mode in (9,10,11):
            result=self.execute(command,mode)
            self.assertEqual(result.returncode,0,result.stderr.decode())
            rows=[json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual(recorder.normalize(spec,rows)["decision"],"INVALID_REFERENCE_NOISE")
            self.assertEqual(rows[-1]["batches"],4 if mode==9 else 32)

    def test_native_scope_and_bad_input_prevent_encoder_execution(self):
        spec=recorder.plan()["workers"][0];command=self.command(spec,"scope")
        for index,value in ((1,"--wrong"),(2,"CPU-RR-5")):
            args=command.copy();args[index]=value
            result=self.execute(args,18)
            self.assertEqual(result.returncode,2)
            self.assertIn(b"CLOCK_CALLS 0 ENCODINGS 0",result.stderr)
        Path(command[6]).write_bytes(b"0"*8)
        result=self.execute(command,18)
        self.assertNotEqual(result.returncode,0)
        self.assertIn(b"ENCODINGS 0",result.stderr)

    def test_actual_reference_command_Job_success_and_timeout_without_real_QPC(self):
        spec=recorder.plan()["workers"][0];command=self.command(spec,"job")
        with patch.dict(os.environ,DORY_TEST_CLOCK_MODE="0"):
            rows=recorder.invoke(command,self.root/"job",time.monotonic()+10)
        self.assertEqual(recorder.normalize(spec,rows)["decision"],"VALID_REFERENCE_BLOCK")
        with patch.dict(os.environ,DORY_TEST_CLOCK_MODE="17"),self.assertRaisesRegex(ValueError,"timeout"):
            recorder.invoke(command,self.root/"timeout",time.monotonic()+.6)
        for name in ("stdout.private","stderr.private"):
            p=self.root/"timeout"/name;p.rename(p.with_suffix(".released"))
        with patch.dict(os.environ,DORY_TEST_CLOCK_MODE="19"),self.assertRaisesRegex(ValueError,"descendant"):
            recorder.invoke(command,self.root/"descendant",time.monotonic()+10)
        for name in ("stdout.private","stderr.private"):
            p=self.root/"descendant"/name;p.rename(p.with_suffix(".released"))

    def test_Job_assignment_failure_and_input_drift_prevent_native_release(self):
        spec=recorder.plan()["workers"][0]
        command=self.command(spec,"unassigned")
        with patch.object(recorder.process,"assign_job",return_value=None),\
                self.assertRaisesRegex(ValueError,"Job assignment"):
            recorder.invoke(command,self.root/"unassigned",time.monotonic()+10)
        self.assertEqual((self.root/"unassigned/stdout.private").read_bytes(),b"")
        original=recorder.process.assign_job
        command=self.command(spec,"drift")
        def assign(pid):
            job=original(pid)
            Path(command[6]).write_bytes(b"0"*8)
            return job
        with patch.object(recorder.process,"assign_job",side_effect=assign),\
                self.assertRaisesRegex(ValueError,"exit/descendant"):
            recorder.invoke(command,self.root/"drift",time.monotonic()+10)
        self.assertEqual((self.root/"drift/stdout.private").read_bytes(),b"")

    def test_real_clock_build_identity_and_stub_rejection_offline_only(self):
        real=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-cpu-tokenizer-qpc-worker-v2\worker.exe")
        if not real.exists():self.skipTest("real recorder offline build unavailable")
        with patch.object(recorder,"invoke") as invoke:
            identity=recorder.prepare_identity(self.archive/"preparation.private.json",real,self.root/"identity")
            prep=recorder.verify(identity)
            self.assertTrue(prep["passed"])
            invoke.assert_not_called()
            with self.assertRaises(FileExistsError):
                recorder.prepare_identity(self.archive/"preparation.private.json",real,self.root/"identity")
        for kind in ("stub","missing_source","wrong_plan","hash","schedule"):
            bad=copy.deepcopy(identity)
            if kind=="stub":
                bad["worker"]=str(self.root/"stub.exe")
                bad["files"][bad["worker"]]=recorder.digest(bad["worker"])
            elif kind=="missing_source":
                bad["files"].pop(str((recorder.baseline.ROOT/recorder.SOURCES[0]).resolve()))
            elif kind=="wrong_plan":bad["plan_sha256"]="wrong"
            elif kind=="hash":bad["files"][bad["worker"]]="0"*64
            else:
                path=self.root/"wrong-schedule"
                path.write_bytes(b"0"*8)
                bad["files"][str(path)]=recorder.digest(path)
                bad["schedules"]["CPU-RR-1"]=str(path)
            with self.subTest(kind=kind),self.assertRaises(ValueError):recorder.verify(bad)
