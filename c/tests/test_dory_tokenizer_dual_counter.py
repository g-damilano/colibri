import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from tools import dory_tokenizer_dual_counter as dual


class DualCounterTests(unittest.TestCase):
    def test_live_release_is_always_denied(self):
        with patch.object(dual,"digest")as digest:
            for authorized in (False,True):
                with self.assertRaisesRegex(ValueError,"execution disabled"):dual.run(authorized=authorized)
            digest.assert_not_called()
        self.assertEqual(dual.proposal.seal(),dual.PLAN_SHA)

    def test_nonce_denial_precedes_any_subprocess_or_input_access(self):
        with tempfile.TemporaryDirectory()as tmp:
            r=Path(tmp)/"request";r.write_text(json.dumps(dict(nonce="expected")))
            with patch.object(dual.sys,"stdin")as stdin,patch.object(dual.subprocess,"run")as run:
                stdin.buffer=io.BytesIO(b"wrong\n")
                with self.assertRaisesRegex(ValueError,"nonce fence"):dual.bootstrap(r)
                run.assert_not_called()


@unittest.skipUnless(os.name=="nt","Windows synthetic native dual-counter qualification")
class NativeDualCounterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.home=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode")
        cls.compiler=cls.home/"dory-tools/winlibs/mingw64/bin/gcc.exe"
        cls.prep=cls.home/"dory-cpu-tokenizer-baseline-v2"
        if not cls.compiler.exists()or not(cls.prep/"long.ids.u32le").exists():
            raise unittest.SkipTest("qualified compiler/frozen vectors unavailable")
        cls.temp=tempfile.TemporaryDirectory();cls.root=Path(cls.temp.name)
        tests=Path(__file__).resolve().parent
        (cls.root/"windows.h").write_bytes((tests/"dory_dual_counter_fake_windows.h").read_bytes())
        source=(
            f'#include "{(tests.parent/"tok.h").as_posix()}"\n'
            '#include <windows.h>\n#include <process.h>\n'
            'static int test_ids[1047],test_count;\n'
            'static void test_load(Tok*t,const char*p){(void)p;memset(t,0,sizeof *t);}\n'
            'static int test_encode(Tok*t,const char*x,int len,int*out,int cap){'
            '(void)t;(void)x;(void)len;(void)cap;fake_encodes++;'
            'if(mode("timeout")&&fake_encodes==1)Sleep(3000);'
            'if(mode("flood")&&fake_encodes==1){for(int k=0;k<200000;k++)putchar(120);fflush(stdout);}'
            'int batch=(fake_encodes-9)/64;LONGLONG step=15625;ULONG64 cstep=15625;'
            'if(mode("short"))step=1;if(mode("long"))step=500000;if(mode("zero_wall"))step=0;'
            'if(fake_encodes>8){'
            'if((mode("wall")||mode("comoving")||mode("opposed"))&&batch==1)step+=3125;'
            'if(mode("comoving")&&batch==1)cstep+=3125;'
            'if(mode("opposed")&&batch==1)cstep-=3125;'
            'if(mode("median")&&batch%2)step+=234;'
            'if(mode("drift")&&batch>=4)step+=1562;}'
            'fake_tick+=step;fake_cycle+=cstep;'
            'if(mode("deadline")&&fake_encodes==8)fake_tick+=140000000;'
            'if(mode("native_deadline")&&fake_encodes==8)fake_tick+=139000000;'
            'memcpy(out,test_ids,(size_t)test_count*4);'
            'if((mode("ids")&&fake_encodes==72)||(mode("warm_ids")&&fake_encodes==1))out[0]^=1;'
            'if(mode("guard")&&fake_encodes==72)out[-1]=0;'
            'if(mode("tailguard")&&fake_encodes==72)out[cap]=0;'
            'return test_count-(mode("count")&&fake_encodes==72);}\n'
            '#define tok_load test_load\n#define tok_encode test_encode\n#define main recorder_main\n'
            f'#include "{(tests/"dory_tokenizer_dual_counter.c").as_posix()}"\n'
            '#undef main\nint main(int argc,char**argv){'
            'if(argc==2){Sleep(5000);return 0;}'
            'if(argc==6){long n;char*d=tk_read_file(argv[5],&n);'
            'if(n>4188){free(d);return 2;}test_count=(int)n/4;memcpy(test_ids,d,(size_t)n);free(d);}'
            'if(mode("bad_json"))puts("not-json");'
            'int r=recorder_main(argc,argv);'
            'if(mode("descendant"))_spawnl(_P_NOWAIT,argv[0],argv[0],"--descendant",NULL);'
            'return mode("bad_exit")?3:r;}\n')
        (cls.root/"stub.c").write_text(source,encoding="utf-8")
        cls.env,_=dual.baseline.clean_environment(cls.compiler)
        built=subprocess.run([str(cls.compiler),*dual.baseline.FLAGS,"-I"+str(cls.root),
            str(cls.root/"stub.c"),"-o",str(cls.root/"stub.exe"),"-lm"],env=cls.env,
            capture_output=True,timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        if built.returncode or built.stderr:
            cls.temp.cleanup();raise AssertionError(built.stderr.decode(errors="replace"))
        cls.manifest=cls.root/"synthetic.private.json"
        cls.manifest.write_text(json.dumps(dict(kind="synthetic_counters_and_encoder",
            executable=str(cls.root/"stub.exe"),files={str(p):dual.digest(p)for p in
            (cls.root/"stub.exe",cls.root/"stub.c",cls.root/"windows.h",tests/"dory_tokenizer_dual_counter.c")})),
            encoding="utf-8")

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def command(self,worker="CYCLE-1",copy_input=None):
        case="long"if worker in("CYCLE-1","CYCLE-4")else"short"
        text=self.prep/(case+".utf8")
        if copy_input:
            dest=self.root/copy_input;dest.write_bytes(text.read_bytes());text=dest
        return [str(self.root/"stub.exe"),dual.SWITCH,worker,
                str(self.home/"dory-serve-link/tokenizer.json"),str(text),str(self.prep/(case+".ids.u32le"))]

    def execute(self,mode="",worker="CYCLE-1"):
        return subprocess.run(self.command(worker),env=dict(self.env,DORY_DUAL_TEST_MODE=mode),
            capture_output=True,timeout=5,creationflags=subprocess.CREATE_NO_WINDOW)

    def test_four_workers_exact_frame_accounting_with_synthetic_counters(self):
        for worker in("CYCLE-1","CYCLE-2","CYCLE-3","CYCLE-4"):
            p=self.execute(worker=worker);self.assertEqual(p.returncode,0,p.stderr.decode())
            rows=[json.loads(l)for l in p.stdout.splitlines()]
            r=dual.normalize(self.command(worker),rows)
            self.assertEqual(r["decision"],"DIAGNOSTIC_BLOCK_COMPLETE")
            self.assertEqual(r["max_encodes_consumed"],520)
            self.assertFalse(r["reference_controls_qualified"])

    def test_native_failures_and_noise_signatures(self):
        decisions=dict(begin_fail="INVALID_COUNTER",end_fail="INVALID_COUNTER",
            backward_cycle="INVALID_COUNTER",wrap_cycle="INVALID_COUNTER",
            stuck_cycle="INVALID_CLOCK_COUNTER",zero_wall="INVALID_CLOCK_COUNTER",qpc_fail="INVALID_COUNTER",
            ids="INVALID_IDS_GUARD",guard="INVALID_IDS_GUARD",tailguard="INVALID_IDS_GUARD",
            count="INVALID_IDS_GUARD",short="INVALID_TIMER",long="INVALID_TIMER",
            bracket="INVALID_COUNTER_BRACKET",native_deadline="INVALID_DEADLINE",wall="INVALID_REFERENCE_NOISE",
            comoving="INVALID_REFERENCE_NOISE",opposed="INVALID_REFERENCE_NOISE",
            median="INVALID_REFERENCE_NOISE",drift="INVALID_REFERENCE_NOISE")
        for mode,decision in decisions.items():
            with self.subTest(mode=mode):
                p=self.execute(mode);self.assertEqual(p.returncode,0,p.stderr.decode())
                rows=[json.loads(l)for l in p.stdout.splitlines()]
                r=dual.normalize(self.command(),rows);self.assertEqual(r["decision"],decision)
                if mode in("wall","comoving","opposed"):
                    self.assertEqual(r["observed_batches"],2)
                    self.assertEqual(r["signature"],dict(wall="WALL_CYCLE_DISSOCIATION",
                        comoving="CO_MOVING_EXCURSION",opposed="OPPOSED_EXCURSION")[mode])
                if mode=="begin_fail":self.assertEqual(rows[1]["encodes"],0)
        for mode in("frequency","coarse","stuck_qpc","backward_qpc","foreign","warm_ids","deadline"):
            with self.subTest(mode=mode):
                p=self.execute(mode);self.assertNotEqual(p.returncode,0)
                self.assertTrue(p.stderr);self.assertNotIn(b'"kind":"end"',p.stdout)

    def test_actual_Job_success_timeout_descendant_exit_json_and_log_failure(self):
        command=self.command()
        with patch.dict(os.environ,DORY_DUAL_TEST_MODE=""):
            rows=dual.qualify_invoke(self.manifest,command,self.root/"job",time.monotonic()+10)
        self.assertEqual(dual.normalize(command,rows)["decision"],"DIAGNOSTIC_BLOCK_COMPLETE")
        for mode in("timeout","descendant","bad_exit","bad_json","flood"):
            with self.subTest(mode=mode),patch.dict(os.environ,DORY_DUAL_TEST_MODE=mode),self.assertRaises(ValueError):
                dual.qualify_invoke(self.manifest,command,self.root/mode,time.monotonic()+(.6 if mode=="timeout"else 10))
            for name in("stdout.private","stderr.private"):
                p=self.root/mode/name;p.rename(p.with_suffix(".released"))

    def test_assignment_drift_and_cleanup_errors_invalidate_without_real_clock(self):
        cmd=self.command(copy_input="assign-input")
        with patch.object(dual.prior.process,"assign_job",return_value=None),self.assertRaisesRegex(ValueError,"assignment"):
            dual.qualify_invoke(self.manifest,cmd,self.root/"unassigned",time.monotonic()+10)
        self.assertEqual((self.root/"unassigned/stdout.private").read_bytes(),b"")
        original=dual.prior.process.assign_job;cmd=self.command(copy_input="drift-input")
        def assign(pid):
            job=original(pid);Path(cmd[4]).write_bytes(b"drift");return job
        with patch.object(dual.prior.process,"assign_job",side_effect=assign),self.assertRaisesRegex(ValueError,"exit/descendant"):
            dual.qualify_invoke(self.manifest,cmd,self.root/"drift",time.monotonic()+10)
        self.assertEqual((self.root/"drift/stdout.private").read_bytes(),b"")
        with patch.dict(os.environ,DORY_DUAL_TEST_MODE=""),patch.object(dual.prior.transport,"files_released",
                side_effect=ValueError("cleanup injection")),self.assertRaisesRegex(ValueError,"cleanup injection"):
            dual.qualify_invoke(self.manifest,self.command(),self.root/"cleanup",time.monotonic()+10)

    def test_real_build_is_offline_only_and_cannot_use_qualification_manifest(self):
        build=self.home/"dory-tokenizer-dual-counter-v1/build.private.json"
        if not build.exists():self.skipTest("real offline build not yet available")
        r=json.loads(build.read_text());self.assertFalse(r["executed"])
        dual.prior.files_ok(r["files"]);self.assertEqual(dual.digest(r["worker"]),r["executable_sha256"])
        imports=dual.prior.qpc_imports(r["worker"])
        self.assertTrue({"QueryThreadCycleTime","GetCurrentThreadId"}<=set(imports["kernel32.dll"]))
        cmd=self.command();cmd[0]=r["worker"]
        with self.assertRaisesRegex(ValueError,"synthetic-only"):dual.synthetic_manifest(build,cmd)
        with self.assertRaisesRegex(ValueError,"execution disabled"):dual.run(authorized=True)
