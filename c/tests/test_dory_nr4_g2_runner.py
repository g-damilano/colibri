import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from tools import dory_nr4_g2_runner as campaign
from tools import dory_nr4_g1_runner as runner
from tools import dory_nr4_g1_fixtures as fixtures
from tools import dory_nr4_performance_protocol as protocol


def native(spec, gain=.06, stop=None):
    rows = []
    l2 = 64*1024*1024
    xn, yn = 4*spec["rows"]*spec["width"], 4*spec["rows"]*spec["outputs"]
    copies = (protocol.rotating_copies(l2, spec["weight_bytes"], xn+2*yn)
              if spec["cache_block"] == "rotating_weights" else 1)
    d = fixtures.dispatch(spec["width"], spec["rows"], 101376)
    rows.append(dict(kind="identity", shape=spec["id"], device=0, cc=120, cap=101376,
                     l2_bytes=l2,copies=copies,owned_bytes=copies*spec["weight_bytes"]+xn+2*yn,
                     runtime_nr=spec["runtime_nr"],template_nr=spec["template_nr"],
                     shared=d["dynamic_shared_bytes"],grid=[(spec["outputs"]+7)//8,len(d["live_rows"])],
                     threads=256,large_o_bitwise_equal=True))
    count = 1 if stop=="INVALID_NOISE" else 10 if stop=="STOP_FUTILITY" else 24
    for q in spec["schedule"][:count]:
        effect = (-.06 if stop=="STOP_FUTILITY" else gain) if q["stage"]=="rc" else 0.
        if stop=="INVALID_NOISE":
            effect=.06
        a,b=2.,2.*(1-effect)
        times=[a,b,b,a] if q["orientation"]=="ABBA" else [b,a,a,b]
        rows.append(dict(q,kind="quartet",iterations=256,event_ms=times,
                         enqueue_ms=[.1]*4,wall_ms=[3.]*4))
    total=sum(sum(r["event_ms"])for r in rows[1:])/1000
    if stop:
        rows.append(dict(kind="stop",decision=stop))
    rows.append(dict(kind="end",launch_calls=66+count*1024,event_seconds=total))
    return rows,struct.pack("<f",1.)*(2*yn//4)


class G2RunnerTests(unittest.TestCase):
    def setUp(self):
        self.plan=protocol.make_plan()
        self.spec=self.plan["shapes"][0]

    def test_default_deny_before_identity_or_file_access(self):
        with patch.object(campaign,"verify") as verify:
            with self.assertRaisesRegex(runner.GateError,"explicit"):
                campaign.run({},{},"missing")
            verify.assert_not_called()

    def test_normalization_exact_parity_dispatch_and_stop_provenance(self):
        rows,data=native(self.spec)
        result=campaign.normalize(self.spec,rows,data)
        self.assertEqual(result["decision"],"PROMISING")
        self.assertTrue(result["comparison"]["bitwise_equal"])
        for stop in ("INVALID_NOISE","STOP_FUTILITY"):
            rows,data=native(self.spec,stop=stop)
            self.assertEqual(campaign.normalize(self.spec,rows,data)["decision"],stop)
        for kind in ("dispatch","missing","counter","schedule","parity","noise_forgery","host_nan"):
            rows,data=native(self.spec)
            if kind=="dispatch":rows[0]["runtime_nr"]=1
            elif kind=="missing":rows.pop(3)
            elif kind=="counter":rows[-1]["launch_calls"]+=1
            elif kind=="schedule":rows[1]["orientation"]="wrong"
            elif kind=="parity":data=data[:-4]+struct.pack("<f",2.)
            elif kind=="noise_forgery":rows.insert(-1,dict(kind="stop",decision="INVALID_NOISE"))
            else:rows[1]["wall_ms"][0]=float("nan")
            with self.subTest(kind=kind),self.assertRaises((runner.GateError,ValueError)):
                campaign.normalize(self.spec,rows,data)

    def simulate(self, root, stop=None, fail_at=None):
        inputs,files={},{}
        for spec in self.plan["shapes"]:
            row={}
            for key in ("weights","activations","schedule"):
                path=root/f"{spec['id']}-{key}"
                data=(bytes(ord("0") if q["orientation"]=="ABBA" else ord("1")
                            for q in spec["schedule"])if key=="schedule" else b"input")
                path.write_bytes(data)
                row[key]=dict(path=str(path),sha256=runner.digest(path),bytes=len(data))
                files[str(path)]=runner.digest(path)
            inputs[spec["id"]]=row
        identity=dict(files=files,worker="worker.exe",policy="CPU simulation only")
        calls=[]
        def invoke(command,directory,deadline):
            key=command[3];calls.append(key)
            if len(calls)==fail_at:raise runner.GateError("injected native failure")
            spec=next(s for s in self.plan["shapes"]if s["id"]==key)
            return native(spec,gain=0. if spec["role"]=="negative_control" else .06,
                          stop=stop if len(calls)==1 else None)
        assets=dict(modes=[dict(module=dict(path="ref.cubin")),dict(module=dict(path="cand.cubin"))])
        with patch.object(campaign,"verify",return_value=assets), \
                patch.object(campaign,"invoke",side_effect=invoke):
            if fail_at:
                with self.assertRaises(runner.GateError):
                    campaign.run(identity,inputs,root/"run",authorized=True)
            else:
                campaign.run(identity,inputs,root/"run",authorized=True)
        return calls,json.loads((root/"run/result.json").read_text())

    def test_full_CPU_campaign_and_first_failure_cancel_later_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ok=root/"ok";ok.mkdir()
            calls,result=self.simulate(ok)
            self.assertEqual(calls,self.plan["screening_order"]+self.plan["held_out_order"])
            self.assertEqual(result["starts"],8)
            self.assertTrue(result["passed"])
            self.assertFalse(result["performance_qualified"])
            for failure in (1,3,7):
                p=root/f"fail{failure}";p.mkdir()
                calls,result=self.simulate(p,fail_at=failure)
                self.assertEqual(len(calls),failure)
                self.assertEqual(result["starts"],failure)
                self.assertEqual(result["decision"],"INVALID_RUN")
            p=root/"noise";p.mkdir()
            calls,result=self.simulate(p,stop="INVALID_NOISE")
            self.assertEqual(len(calls),1)
            self.assertEqual(result["decision"],"INVALID_NOISE")
