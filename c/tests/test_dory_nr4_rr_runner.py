import copy
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from tools import dory_nr4_rr_noise_protocol as protocol
from tools import dory_nr4_rr_runner as campaign
from tools import dory_nr4_g1_runner as gates


def native(spec,noisy=False):
    header = dict(kind="identity",worker_id=spec["id"],condition=spec["condition"],module="reference",
                  module_count=1,device=0,uuid=campaign.transport.UUID,cc=120,cap=101376,
                  l2_bytes=67108864,copies=10,owned_bytes=150577152,runtime_nr=1,template_nr=1,
                  shared=32272,grid=[320,1],threads=256,registers=46,local_bytes=0,static_shared_bytes=0,
                  binary_version=120,correctness_bitwise_equal=True,guard_unchanged=True)
    warm = [dict(kind="warmup",module="reference",chunk=i,launches=n,event_ms=2.,enqueue_ms=.1,wall_ms=3.)
            for i,n in enumerate(spec["warmup_chunks"],1)]
    quartets = []
    for q in spec["schedule"]:
        a,b = 2.,(3. if noisy else 2.)
        times = [a,b,b,a] if q["orientation"] == "ABBA" else [b,a,a,b]
        quartets.append(dict(q,kind="quartet",iterations=256,event_ms=times,
                             enqueue_ms=[.1]*4,wall_ms=[4.]*4))
    footer = dict(kind="end",module="reference",launch_calls=spec["max_launch_calls"],
                  timed_candidate_launches=0,warmup_event_seconds=len(warm)*.002,
                  measured_event_seconds=sum(sum(q["event_ms"]) for q in quartets)/1000.)
    return [header,*warm,*quartets,footer],struct.pack("<f",1.)*(campaign.YN//4)


class RRRunnerTests(unittest.TestCase):
    def test_default_deny_before_any_identity_read(self):
        with patch.object(campaign,"verify") as verify:
            with self.assertRaisesRegex(gates.GateError,"explicit"):
                campaign.run({},"missing")
            verify.assert_not_called()

    def test_release_fence_denies_before_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"request"
            path.write_text(json.dumps(dict(nonce="expected")))
            with patch.object(campaign.sys,"stdin") as stdin,patch.object(campaign.subprocess,"run") as run:
                stdin.buffer = io.BytesIO(b"wrong\n")
                with self.assertRaisesRegex(gates.GateError,"fence"):
                    campaign.bootstrap(path)
                run.assert_not_called()

    def test_normalization_identity_guard_parity_counters_order_and_host_clocks(self):
        spec = protocol.make_plan()["workers"][1]
        rows,data = native(spec)
        record,result = campaign.normalize(spec,rows,data,data*2,1.)
        self.assertEqual(record["launch_calls"],16385)
        self.assertEqual(result["decision"],"STABLE_REFERENCE_BLOCK")
        for kind in ("candidate","module_count","guard","dispatch","allocation","counter","timer",
                     "warmorder","warmhost","missing","reordered","parity","candidate_count","extra"):
            rows,data = native(spec)
            if kind=="candidate":rows[-2]["module"]="candidate"
            elif kind=="module_count":rows[0]["module_count"]=2
            elif kind=="guard":rows[0]["guard_unchanged"]=False
            elif kind=="dispatch":rows[0]["runtime_nr"]=4
            elif kind=="allocation":rows[0]["copies"]=11
            elif kind=="counter":rows[-1]["launch_calls"]+=1
            elif kind=="timer":rows[-1]["warmup_event_seconds"]+=.1
            elif kind=="warmorder":rows[1]["chunk"]=2
            elif kind=="warmhost":rows[1]["wall_ms"]=-1
            elif kind=="missing":rows.pop(2)
            elif kind=="reordered":rows[1],rows[-2]=rows[-2],rows[1]
            elif kind=="candidate_count":rows[-1]["timed_candidate_launches"]=1
            elif kind=="extra":rows.append(rows[-1])
            else:data=data[:-4]+struct.pack("<f",2.)
            with self.subTest(kind=kind),self.assertRaises((gates.GateError,ValueError)):
                campaign.normalize(spec,rows,data,struct.pack("<f",1.)*(2*campaign.YN//4),1.)

    def test_closed_command_rejects_scope_before_hash_reads(self):
        with patch.object(campaign,"check_files") as check:
            for command in ([],["bad"]*10,["bad"]*11):
                with self.assertRaises(gates.GateError):
                    campaign.validate_command(command,{},"")
            check.assert_not_called()

    def simulate(self,root,noisy=False,fail_at=None,parity_at=None,expire_at=None):
        plan = protocol.make_plan()
        pair = root/"pair"
        pair.write_bytes(struct.pack("<f",1.)*(2*campaign.YN//4))
        identity = dict(worker="worker",cubin="reference",weights="w",activations="x",
                        retained_pair=str(pair),schedules={s["id"]:"schedule" for s in plan["workers"]})
        calls,clock = [],[0.]
        def invoke(command,directory,deadline):
            calls.append(command[3])
            if len(calls)==fail_at:
                raise gates.GateError("injected RR transport failure")
            spec = next(s for s in plan["workers"] if s["id"]==command[3])
            rows,data = native(spec,noisy=noisy)
            if len(calls)==parity_at:
                data=data[:-4]+struct.pack("<f",2.)
            if len(calls)==expire_at:
                clock[0]=181.
            return rows,data,1.
        with patch.object(campaign,"verify",return_value=plan), \
                patch.object(campaign,"invoke",side_effect=invoke), \
                patch.object(campaign.time,"monotonic",side_effect=lambda:clock[0]):
            if fail_at or parity_at or expire_at:
                with self.assertRaises(gates.GateError):
                    campaign.run(identity,root/"run",authorized=True)
            else:
                campaign.run(identity,root/"run",authorized=True)
        return calls,json.loads((root/"run/result.json").read_text())

    def test_complete_noisy_diagnostic_has_no_candidate_or_performance_credit(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls,result = self.simulate(Path(tmp),noisy=True)
            self.assertEqual(calls,["RR-1","RR-2","RR-3","RR-4"])
            self.assertTrue(result["passed"]) # Procedural completeness,not stable noise.
            self.assertEqual(result["decision"],"NOISE_UNRESOLVED")
            self.assertEqual(result["analysis"]["launch_calls"],57476)
            self.assertEqual(sum(len(r["quartets"]) for r in result["records"]),48)
            self.assertFalse(result["candidate_timing_allowed"])
            self.assertFalse(result["performance_qualified"])

    def test_first_middle_final_failure_and_expiry_prevent_later_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            for position in (1,2,4):
                root = Path(tmp)/f"failure{position}";root.mkdir()
                calls,result = self.simulate(root,fail_at=position)
                self.assertEqual(len(calls),position)
                self.assertEqual(result["starts"],position)
                self.assertEqual(result["decision"],"INVALID_RECORD_STOP")
            root=Path(tmp)/"parity";root.mkdir()
            calls,result=self.simulate(root,parity_at=2)
            self.assertEqual(len(calls),2)
            self.assertEqual(result["decision"],"INVALID_RECORD_STOP")
            root=Path(tmp)/"expiry";root.mkdir()
            calls,result=self.simulate(root,expire_at=1)
            self.assertEqual(len(calls),1)
            self.assertEqual(result["decision"],"INVALID_RECORD_STOP")
