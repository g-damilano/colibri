from pathlib import Path
import tempfile
import unittest
from tools import dory_prefix_restore_preflight as p


def artifact_claims():
    return {r:{k:dict(sha256=r+"-"+k)for k in("worker","backend","runtime")}for r in p.ROLES}


def launch_fixture():
    artifacts=artifact_claims();events=[]
    for role in sorted(p.ROLES):
        events.append(dict(kind="init",role=role,nonce="fixture",seq=len(events)+1,
            plan_sha256=p.PLAN_SHA,PDL="0",fresh_selector_state=True,stream=role+"-stream",
            worker_sha256=artifacts[role]["worker"]["sha256"],
            loaded_backend_sha256=artifacts[role]["backend"]["sha256"],
            loaded_runtime_sha256=artifacts[role]["runtime"]["sha256"]))
        for site in sorted(p.SITES):
            events.append(dict(kind="launch",role=role,nonce="fixture",seq=len(events)+1,
                site=site,route="ordinary",PDL_attribute=False,stream=role+"-stream"))
    return events,artifacts


def fault_fixture():
    return [dict(point=pt,injection="status_return_only",actual_device_fault=False,
        failure_observed=True,published_success=False,retried_failed_state=False,
        read_failed_buffers=False,enqueued_ops=0 if pt=="preflight"else 1,
        checkpoint_valid=False,device_failed=True)for pt in sorted(p.FAULTS)]


class RestorePreflightTests(unittest.TestCase):
    def test_positive_fixture_is_not_native_qualification(self):
        e,a=launch_fixture();r=p.launch_log(e,"fixture",a)
        self.assertFalse(r["native_hook_provenance_qualified"])
        self.assertEqual(r["events"],16)
        self.assertFalse(p.faults(fault_fixture())["real_lost_device_cleanup_qualified"])

    def test_bad_route_stream_identity_nonce_coverage_rejected(self):
        for kind in("PDL","stream","identity","nonce","sequence","missing","init","extra"):
            e,a=launch_fixture()
            if kind=="PDL":e[1]["PDL_attribute"]=True
            if kind=="stream":e[1]["stream"]="foreign"
            if kind=="identity":e[0]["loaded_backend_sha256"]="wrong"
            if kind=="nonce":e[1]["nonce"]="replay"
            if kind=="sequence":e[1]["seq"]=True
            if kind=="missing":e.pop()
            if kind=="init":e[0]["fresh_selector_state"]=False
            if kind=="extra":e[1]["site"]="unknown_kernel"
            with self.subTest(kind=kind),self.assertRaises(ValueError):p.launch_log(e,"fixture",a)

    def test_environment_only_does_not_prove_launch_route(self):
        e,a=launch_fixture()
        e=[r for r in e if r["kind"]=="init"]
        with self.assertRaises(ValueError):p.launch_log(e,"fixture",a)

    def test_faults_no_retry_or_buffer_reads_or_lost_device_claim(self):
        for field,value in(("published_success",True),("retried_failed_state",True),
                            ("read_failed_buffers",True),("device_failed",False),
                            ("actual_device_fault",True),("failure_observed",False)):
            rows=fault_fixture();rows[0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):p.faults(rows)
        rows=fault_fixture();next(r for r in rows if r["point"]=="preflight")["enqueued_ops"]=1
        with self.assertRaises(ValueError):p.faults(rows)
        with self.assertRaises(ValueError):p.faults(fault_fixture()[:-1])

    def test_owned_and_checked_cleanup_not_void_ack(self):
        r=dict(private_job_membership_verified=True,unowned_processes_touched=False,
            active_job_processes=0,controller_handles_closed=True,files_released=True,
            buffer_release_status="checked_success",completion_status="checked_success")
        self.assertFalse(p.cleanup(r)["actual_CUDA_release_provenance_qualified"])
        for field,value in(("active_job_processes",1),("unowned_processes_touched",True),
                            ("buffer_release_status","void_free_called"),("files_released",False)):
            bad=dict(r,**{field:value})
            with self.subTest(field=field),self.assertRaises(ValueError):p.cleanup(bad)

    def test_device_admission_interval_payload_and_foreign_owner_gates(self):
        expected=dict(device_uuid="fixtureGPU",pair_sha256="pair",owner_nonce="fixture",
                      clock_id="fixtureclock",required_initialized_payload_bytes=4096)
        r=dict(expected,kind="initialized_private_pair_lease",start_tick=10,end_tick=30,
               initialized_payload_bytes=4096,allocation_only=False,
               foreign_owner_interference=False,display_or_driver_mutation=False)
        self.assertFalse(p.device_admission(r,expected,12,28)["provider_provenance_qualified"])
        for field,value in(("start_tick",13),("end_tick",27),("clock_id","other"),
                            ("pair_sha256","foreign"),("initialized_payload_bytes",1),
                            ("allocation_only",True),("foreign_owner_interference",True),
                            ("display_or_driver_mutation",True)):
            with self.subTest(field=field),self.assertRaises(ValueError):
                p.device_admission(dict(r,**{field:value}),expected,12,28)

    def test_actual_files_not_claimed_build_success(self):
        home=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode")
        if not home.exists():self.skipTest("approved scratch unavailable")
        with tempfile.TemporaryDirectory(dir=home)as tmp:
            root=Path(tmp);packet={}
            backend=root/"backend";backend.write_bytes(b"not the qualified backend")
            for role in sorted(p.ROLES):
                packet[role]={}
                for kind in("worker","backend","runtime","source_manifest"):
                    f=root/(role+"-"+kind);f.write_bytes((role+kind).encode())
                    packet[role][kind]=dict(path=str(f),sha256=p.base.digest(f))
            with self.assertRaisesRegex(ValueError,"qualified backend"):p.paired_artifacts(packet)
            packet["candidate"]["worker"]["sha256"]="0"*64
            with self.assertRaisesRegex(ValueError,"artifact bytes"):p.paired_artifacts(packet)
            with self.assertRaises(ValueError):p.paired_artifacts({})

    def test_actual_preflight_stays_disabled_without_native_evidence(self):
        home=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode")
        if not(home/"dory-prefix-restore-launch-audit-v3/audit.private.json").exists():
            self.skipTest("private matched audit unavailable")
        r=p.audit_available(home)
        self.assertEqual(r["decision"],"HOLD_BEFORE_NATIVE_START")
        self.assertEqual(len(r["missing_native_evidence"]),6)
        self.assertFalse(r["live_release_available"]);self.assertFalse(r["native_harness_qualified"])
        self.assertFalse(r["G1_selected"]);self.assertFalse(r["fixture_receipts_can_release"])
