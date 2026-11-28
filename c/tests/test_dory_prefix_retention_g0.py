import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from tools import dory_prefix_retention_g0 as g0


def synthetic():
    rows=[]
    for cache,count in (("per_loop",72),("last_loop",27)):
        for cap in (256,1024,2048,8192):
            slots=count if cap>1024 else 0
            for stage in ("short_save","long_save","short_resave","reset_invalid","prepare_miss","prefix_free"):
                free=stage=="prefix_free";short=stage=="short_save"
                reserved=0 if free else 10240+slots*(22 if short else 1024)*8192
                rows.append(dict(cache=cache,capacity=cap,stage=stage,
                    valid=int(stage in("short_save","long_save","short_resave")),
                    ring_slots=0 if free else slots,
                    last_copy_ring_bytes=0 if free else slots*(1024 if stage=="long_save"else 22)*8192,
                    reserved_device_payload_bytes=reserved,mock_live_prefix_bytes=reserved))
    return rows


class PrefixRetentionTests(unittest.TestCase):
    def test_default_denial_before_input_read(self):
        with patch.object(g0.baseline,"digest")as digest,self.assertRaisesRegex(ValueError,"authorization"):
            g0.run("missing","missing","missing")
        digest.assert_not_called()

    def test_exact_mapping_reset_extraction_and_contracts(self):
        h=(g0.ROOT/"c/dory.h").read_text(encoding="utf-8")
        text=g0.bindings()
        for name,sig in (("dory_physical","static int "),("dory_cache_slot","static int "),
                         ("dory_state_reset","static void ")):
            self.assertIn(g0.extract(h,name,sig),text)
        self.assertIn("dory_prefix_invalidate(s);",text)
        self.assertNotIn("dory_prefix_free(s);",g0.extract(h,"dory_state_reset","static void "))

    def test_lifecycle_count_scope_and_byte_rejections(self):
        rows=synthetic();summary=g0.validate(rows)
        self.assertEqual(len(summary),8)
        self.assertEqual(summary[2]["retained_after_miss_bytes"],603990016)
        self.assertEqual(summary[6]["retained_after_miss_bytes"],226502656)
        for kind in ("drop","bytes","invalidate","copy","slots","free"):
            bad=copy.deepcopy(rows)
            if kind=="drop":bad.pop()
            elif kind=="bytes":bad[16]["reserved_device_payload_bytes"]=0
            elif kind=="invalidate":bad[16]["valid"]=1
            elif kind=="copy":bad[14]["last_copy_ring_bytes"]+=4
            elif kind=="slots":bad[12]["ring_slots"]+=1
            else:bad[17]["mock_live_prefix_bytes"]=1
            with self.subTest(kind=kind),self.assertRaises(ValueError):g0.validate(bad)

    def test_retained_native_control_flow_probe_replay(self):
        root=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-prefix-retention-g0-v1")
        if not(root/"g0.private.json").exists():self.skipTest("new retention probe not yet collected")
        r=json.loads((root/"g0.private.json").read_text());self.assertTrue(r["passed"])
        g0.frozen.files_ok(r["sources"]);g0.frozen.files_ok(r["files"])
        self.assertEqual(g0.baseline.digest(root/"retention-g0.exe"),r["executable_sha256"])
        self.assertEqual((root/"mapping.private.h").read_text(),g0.bindings())
        rows=[json.loads(line)for line in (root/"probe.stdout.private").read_text().splitlines()]
        self.assertEqual(g0.validate(rows),r["summary"])
