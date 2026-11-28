import copy
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from tools import dory_tokenizer_live_controller as live
from test_dory_tokenizer_cycle_proposal import block
import test_dory_tokenizer_dual_counter as native_fixture

HOME=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode")
SEAL=HOME/"dory-tokenizer-dual-counter-v1/release-identity/identity.private.json"


def records(spec,noise=False):
    b=block(spec);rows=b["rows"]
    if noise:
        rows=rows[:2];rows[1]["qpc_end_lo"]+=100000;rows[1]["qpc_end_hi"]+=100000
    r=live.dual.proposal.replay_worker(spec,b["header"],rows)
    return [dict(b["header"],kind="header"),*[dict(row,kind="batch")for row in rows],
            dict(kind="end",decision=r["decision"],encodes=r["max_encodes_consumed"],
                 observed_batches=len(rows),candidate_encodes=0)]


class LiveControllerTests(unittest.TestCase):
    def test_default_denial_has_no_reads_claims_or_process(self):
        with patch.object(live,"qualified_sources")as q,patch.object(live,"verify")as v, \
                patch.object(live,"invoke")as invoke:
            for authorized in (False,None,1,"yes"):
                with self.assertRaisesRegex(ValueError,"explicit single"):live.run("missing","missing",authorized=authorized)
            q.assert_not_called();v.assert_not_called();invoke.assert_not_called()

    @unittest.skipUnless(SEAL.exists(),"verified55file seal unavailable")
    def test_real_identity_and_canonical_claim_are_output_independent(self):
        bound=live.verify(SEAL)
        self.assertEqual(len(bound["identity"]["files"]),55)
        self.assertEqual(live.digest(bound["worker"]),live.IMAGE_SHA)
        self.assertEqual(live.claim_path(bound),SEAL.parent/"single-diagnostic.claim.private.json")
        for spec in live.dual.plan()["workers"]:
            cmd=live.command_for(bound,spec)
            live.dual.validate_command(cmd,{f:live.digest(f)for f in[cmd[0],*cmd[3:]]})
        with tempfile.TemporaryDirectory()as tmp:
            copy_path=Path(tmp)/"seal.json";copy_path.write_bytes(SEAL.read_bytes())
            self.assertEqual(live.claim_path(live.verify(copy_path)),live.claim_path(bound))
            bad=json.loads(copy_path.read_text());bad["files"][bound["worker"]]="0"*64
            copy_path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError,"pinned55"):live.verify(copy_path)

    @unittest.skipUnless(os.name=="nt" and SEAL.exists(),"Windows verified seal")
    def test_controller_simulated_success_noise_failures_deadlines_and_no_retry(self):
        bound=live.verify(SEAL)
        sources={str(Path(live.__file__).resolve()):live.digest(live.__file__)}
        base_sources=dict(sources)
        specs=live.dual.plan()["workers"]
        with tempfile.TemporaryDirectory()as tmp:
            for kind in ("success","noise","fail1","fail2","fail4","identity","deadline","predeadline",
                         "drift","source_drift","bad_footer"):
                root=Path(tmp)/kind;root.mkdir();out=root/"campaign";calls=[];clock=[0.]
                claim=root/"single.claim";checks=[0]
                fence=root/"source-sentinel";fence.write_bytes(b"bound")
                sources=dict(base_sources);sources[str(fence)]=live.digest(fence)
                def verify(path):
                    checks[0]+=1
                    if kind=="identity" and checks[0]==2:raise ValueError("identity injected")
                    if kind=="predeadline" and checks[0]==2:clock[0]=76.
                    return bound
                def invoke(packet,directory,deadline):
                    ordinal=len(calls);calls.append(packet)
                    if kind==f"fail{ordinal+1}":raise ValueError("worker failure injected")
                    if kind=="deadline":clock[0]=76.
                    if kind=="drift":raise ValueError("postworker source drift")
                    if kind=="source_drift":fence.write_bytes(b"changed")
                    rows=records(specs[ordinal],kind=="noise")
                    if kind=="bad_footer":rows[-1]["candidate_encodes"]=1
                    return rows
                with patch.object(live,"qualified_sources",return_value=sources), \
                        patch.object(live,"verify",side_effect=verify), \
                        patch.object(live,"claim_path",return_value=claim), \
                        patch.object(live,"invoke",side_effect=invoke), \
                        patch.object(live.time,"monotonic",side_effect=lambda:clock[0]):
                    if kind in("success","noise"):live.run(SEAL,out,authorized=True)
                    else:
                        with self.assertRaises(ValueError):live.run(SEAL,out,authorized=True)
                    receipt=json.loads((out/"receipt.private.json").read_text())
                    self.assertTrue(claim.exists())
                    expected=4 if kind=="success"else int(kind[-1])if kind.startswith("fail")else 0 if kind in("identity","predeadline")else 1
                    self.assertEqual(receipt["worker_attempts"],expected)
                    self.assertEqual(len(calls),expected)
                    self.assertFalse(receipt["reference_controls_qualified"])
                    self.assertFalse(receipt["candidate_timing_allowed"])
                    self.assertFalse(receipt["performance_qualified"])
                    self.assertFalse(receipt["release_pending"])
                    self.assertEqual(receipt["diagnostic_complete"],kind=="success")
                    self.assertEqual(len(receipt["cancelled_workers"]),4-expected)
                    before=len(calls)
                    with self.assertRaises(FileExistsError):live.run(SEAL,root/"retry",authorized=True)
                    self.assertEqual(len(calls),before)
                    self.assertFalse((root/"retry").exists())
                    if kind=="bad_footer":self.assertEqual(len(receipt["records"]),1)

    def test_no_unclaimed_direct_invoke_and_nonce_fence(self):
        with patch.object(live.subprocess,"Popen")as popen,self.assertRaises(ValueError):
            live.invoke({},Path("unused"),time.monotonic()+1)
        popen.assert_not_called()
        with tempfile.TemporaryDirectory()as tmp:
            p=Path(tmp)/"request";p.write_text(json.dumps(dict(nonce="right")))
            with patch.object(live.sys,"stdin")as stdin,patch.object(live.subprocess,"run")as run:
                stdin.buffer=io.BytesIO(b"wrong\n")
                with self.assertRaisesRegex(ValueError,"nonce fence"):live.bootstrap(p)
                run.assert_not_called()

    @unittest.skipUnless(os.name=="nt" and SEAL.exists(),"Windows verified seal")
    def test_receipt_IO_failure_consumes_claim_without_worker_release(self):
        bound=live.verify(SEAL);sources={str(Path(live.__file__).resolve()):live.digest(live.__file__)}
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);claim=root/"claim"
            with patch.object(live,"qualified_sources",return_value=sources), \
                    patch.object(live,"verify",return_value=bound),patch.object(live,"claim_path",return_value=claim), \
                    patch.object(live,"persist",side_effect=OSError("disk injected")),patch.object(live,"invoke")as invoke:
                with self.assertRaisesRegex(OSError,"disk injected"):live.run(SEAL,root/"out",authorized=True)
                self.assertTrue(claim.exists());invoke.assert_not_called()
                with self.assertRaises(FileExistsError):live.run(SEAL,root/"retry",authorized=True)

    @unittest.skipUnless(os.name=="nt" and SEAL.exists(),"Windows verified seal")
    def test_live_child_state_and_native_start_claim_prevent_duplicate_release(self):
        bound=live.verify(SEAL);sources={str(Path(live.__file__).resolve()):live.digest(live.__file__)}
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);out=root/"campaign";out.mkdir();worker_dir=out/"CYCLE-1";worker_dir.mkdir()
            claim=root/"claim"
            claim.write_text(json.dumps(dict(experiment_id=live.EXPERIMENT,seal_sha256=live.SEAL_SHA,
                                            output=str(out),controller_files=sources)))
            receipt=dict(decision="INVALID_RUN",diagnostic_complete=False,release_pending=True,worker_attempts=1,results=[])
            (out/"receipt.private.json").write_text(json.dumps(receipt))
            command=live.command_for(bound,live.dual.plan()["workers"][0])
            packet=dict(identity_path=str(SEAL),seal_sha256=live.SEAL_SHA,plan_sha256=live.dual.PLAN_SHA,
                        controller_files=sources,command=command,files={f:live.digest(f)for f in[command[0],*command[3:]]},
                        claim=str(claim),campaign_directory=str(out),worker_directory=str(worker_dir),nonce="nonce")
            request=root/"request";request.write_text(json.dumps(packet))
            with patch.object(live,"qualified_sources",return_value=sources), \
                    patch.object(live,"claim_path",return_value=claim), \
                    patch.object(live.subprocess,"run")as run:
                run.return_value.returncode=0
                with patch.object(live.sys,"stdin")as stdin:
                    stdin.buffer=io.BytesIO(b"nonce\n");self.assertEqual(live.bootstrap(request),0)
                with patch.object(live.sys,"stdin")as stdin,self.assertRaises(FileExistsError):
                    stdin.buffer=io.BytesIO(b"nonce\n");live.bootstrap(request)
                self.assertEqual(run.call_count,1)  # mock only;never a real image release
                for key,value in (("worker_attempts",2),("decision","INVALID_REFERENCE_NOISE"),("release_pending",False)):
                    bad=dict(receipt);bad[key]=value
                    (out/"receipt.private.json").write_text(json.dumps(bad))
                    with self.assertRaisesRegex(ValueError,"post-failure"):live.validate_packet(packet)


@unittest.skipUnless(os.name=="nt","Windows synthetic Job controller path")
class NativeLiveControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture=native_fixture.NativeDualCounterTests;cls.fixture.setUpClass()
        cls.helper=cls.fixture(methodName="test_four_workers_exact_frame_accounting_with_synthetic_counters")

    @classmethod
    def tearDownClass(cls):cls.fixture.tearDownClass()

    def packet(self,copy_input=None):
        command=self.helper.command(copy_input=copy_input)
        return dict(qualification_manifest=str(self.fixture.manifest),command=command,
                    controller_files={str(Path(live.__file__).resolve()):live.digest(live.__file__)},
                    files={f:live.digest(f)for f in[command[0],*command[3:]]})

    def test_new_live_Job_body_with_synthetic_image_only(self):
        root=self.fixture.root;packet=self.packet()
        with patch.dict(os.environ,DORY_DUAL_TEST_MODE=""):
            rows=live.invoke(packet,root/"live-job",time.monotonic()+10)
        self.assertEqual(live.dual.normalize(packet["command"],rows)["decision"],"DIAGNOSTIC_BLOCK_COMPLETE")
        real_build=self.fixture.home/"dory-tokenizer-dual-counter-v1/build.private.json"
        if real_build.exists():
            bad=copy.deepcopy(packet);built=json.loads(real_build.read_text())
            bad["qualification_manifest"]=str(real_build);bad["command"][0]=built["worker"]
            bad["files"]={f:live.digest(f)for f in[bad["command"][0],*bad["command"][3:]]}
            with patch.object(live.subprocess,"Popen")as popen,self.assertRaisesRegex(ValueError,"synthetic-only"):
                live.invoke(bad,root/"forbidden-real",time.monotonic()+10)
            popen.assert_not_called()
        for mode in ("timeout","descendant","bad_exit","bad_json","flood"):
            with self.subTest(mode=mode),patch.dict(os.environ,DORY_DUAL_TEST_MODE=mode),self.assertRaises(ValueError):
                live.invoke(packet,root/("live-"+mode),time.monotonic()+(.6 if mode=="timeout"else 10))
            for name in("stdout.private","stderr.private"):
                p=root/("live-"+mode)/name;p.rename(p.with_suffix(".released"))

    def test_new_live_Job_assignment_drift_and_cleanup_failures(self):
        root=self.fixture.root
        with patch.object(live.dual.prior.process,"assign_job",return_value=None),self.assertRaisesRegex(ValueError,"assignment"):
            live.invoke(self.packet(),root/"live-assign",time.monotonic()+10)
        self.assertEqual((root/"live-assign/stdout.private").read_bytes(),b"")
        packet=self.packet(copy_input="live-drift-input");original=live.dual.prior.process.assign_job
        def assign(pid):
            job=original(pid);Path(packet["command"][4]).write_bytes(b"drift");return job
        with patch.object(live.dual.prior.process,"assign_job",side_effect=assign),self.assertRaisesRegex(ValueError,"exit/descendant"):
            live.invoke(packet,root/"live-drift",time.monotonic()+10)
        self.assertEqual((root/"live-drift/stdout.private").read_bytes(),b"")
        with patch.dict(os.environ,DORY_DUAL_TEST_MODE=""),patch.object(live.dual.prior.transport,
                "files_released",side_effect=ValueError("cleanup injected")),self.assertRaisesRegex(ValueError,"cleanup injected"):
            live.invoke(self.packet(),root/"live-cleanup",time.monotonic()+10)
