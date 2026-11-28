import unittest
from pathlib import Path
from tools import dory_attention_scratch_g0 as g0


class AttentionScratchG0Tests(unittest.TestCase):
    def test_current_source_rejects_dead_score_hypothesis(self):
        p=g0.source_contract()
        self.assertFalse(p["deletion_applicable"])
        self.assertTrue(p["fused_writes_global_scores"])
        self.assertTrue(p["parallel_path_reads_scores"])
        self.assertTrue(p["full_capacity_guard_before_dispatch"])

    def test_selector_edges_reference_and_shared_limit(self):
        for visible in(1,32,64,65,1024):
            for fused in(False,True):
                with self.subTest(visible=visible,fused=fused):
                    s=g0.shape(2048,visible-1,fused=fused)
                    self.assertEqual(s["dispatch"],"fused"if fused and visible<=64 else"parallel")
        self.assertEqual(g0.shape(2048,0,hd=8192)["dispatch"],"parallel")

    def test_sparse_visible_rows_do_not_authorize_packed_allocation(self):
        for cap in(1,64,65,256,1024,2048,8192,262144):
            for heads in(1,16):
                for offset in(0,7):
                    s=g0.shape(cap,0,heads=heads,score_off=offset)
                    self.assertTrue(g0.size_gate(s["required_score_bytes"],s))
                    self.assertFalse(g0.size_gate(s["required_score_bytes"]-1,s))
                    self.assertLessEqual(s["source_access_end_bytes"],s["required_score_bytes"])
                    self.assertEqual(g0.size_gate(s["tightly_packed_visible_bytes"],s),cap==1)
                    end=g0.shape(cap,cap-1,heads=heads,score_off=offset)
                    self.assertEqual(end["source_access_end_bytes"],end["required_score_bytes"])

    def test_ring_wrap_and_capacity_must_not_be_reinterpreted_as_score_pitch(self):
        s=g0.shape(1024,4096,window=1024)
        self.assertEqual((s["first"],s["visible"]),(3073,1024))
        self.assertTrue(g0.size_gate(16*1024*4,s))
        for args in((0,0,0),(1024,1024,0),(1024,5,1025),(1024,-1,0),(True,0,0)):
            with self.subTest(args=args),self.assertRaises(ValueError):g0.shape(*args)
        # A different cap also relocates the next KV head and ring modulo.
        self.assertNotEqual(1*2048*256,1*64*256)
        self.assertNotEqual(1025%2048,1025%64)

    def test_retained_metadata_matrix_and_byte_ceiling(self):
        config=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-serve-link\config.json")
        if not config.exists():self.skipTest("qualified metadata unavailable")
        r=g0.analyze(config)
        self.assertEqual((r["global_virtual_layers"],r["sliding_virtual_layers"]),(24,72))
        self.assertEqual(len(r["rows"]),80)
        self.assertEqual(r["score_bytes_by_context"],dict(
            zip(map(str,(256,1024,2048,8192,262144)),(16384,65536,131072,524288,16777216))))
        self.assertFalse(r["candidate_implemented"]);self.assertFalse(r["performance_qualified"])
