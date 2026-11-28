import unittest
from tools import dory_prefix_restore_contract as c


class PrefixRestoreContractTests(unittest.TestCase):
    def test_source_writer_stream_publication_map(self):
        r=c.source_map()
        self.assertEqual(len(r["sites"]),8)
        self.assertFalse(r["optional_PDL_native_ordering_qualified"])
        self.assertIn("headless",r["position_semantics"])

    def test_exact_zero_one_two_span_pitch_and_descriptor_preflight(self):
        self.assertEqual(c.regions(8,7,2,3,[]),())
        r=c.regions(8,7,2,3,[(0,2),(6,7)])
        self.assertEqual(r,(((0,0,6),(24,21,6)),((18,18,3),(42,39,3))))
        for spans in([(-1,1)],[(0,8)],[(2,3),(1,2)],[(0,2),(1,3)],[(0,1)]*3):
            with self.subTest(spans=spans),self.assertRaises(ValueError):c.regions(8,7,2,3,spans)

    def test_pending_save_write_restore_and_repeated_restore(self):
        cases=c.scenarios()
        self.assertEqual(len(cases),24)
        self.assertTrue(all(x["rounds"]==4 for x in cases))

    def test_headless_position_is_not_device_retirement(self):
        s=c.QueueModel(8,7,True)
        before=s.bytes();self.assertTrue(s.forward(3))
        self.assertEqual(s.pos,10);self.assertEqual(s.live[0][0],100000)
        self.assertTrue(s.pending);self.assertNotEqual(before,s.bytes())
        self.assertTrue(s.restore());self.assertEqual(s.pos,7)
        self.assertTrue(s.pending);self.assertTrue(s.drain())

    def test_cancel_at_chunk_boundary_preserves_queued_extent(self):
        for rows in(1,3,8):
            a,b=(c.QueueModel(8,7,s)for s in(False,True))
            for state in(a,b):
                state.forward(rows)  # cancellation: no subsequent forward issued
                state.restore();state.drain()
            self.assertEqual(a.bytes(),b.bytes())

    def test_partial_forward_failure_cannot_authorize_restore(self):
        for accepted in range(4):
            s=c.QueueModel(8,7,True)
            self.assertFalse(s.forward(3,fail_after=accepted))
            self.assertEqual(s.pos,7);self.assertFalse(s.valid);self.assertTrue(s.failed)
            with self.assertRaises(ValueError):s.restore()

    def test_restore_partial_acceptance_and_submit_failure_quarantine(self):
        # Two spans: hidden plus K/V for each span = five queued tasks.
        for fail in range(6):
            s=c.QueueModel(8,15,True);s.forward(3)
            self.assertFalse(s.restore(fail_after=fail))
            self.assertFalse(s.valid);self.assertTrue(s.failed)
            with self.assertRaises(ValueError):s.restore()
        s=c.QueueModel(8,15,True);s.forward(3)
        self.assertFalse(s.restore(submit_ok=False))
        self.assertEqual(s.pos,18);self.assertFalse(s.valid)

    def test_late_completion_failure_and_foreign_identity(self):
        s=c.QueueModel(8,7,True);s.forward(3);s.restore()
        self.assertFalse(s.drain(fail_at=1));self.assertFalse(s.valid)
        with self.assertRaises(ValueError):s.restore()
        s=c.QueueModel(8,7,True);s.forward(3)
        with self.assertRaises(ValueError):s.restore(identity=False)

    def test_zero_ring_span_still_restores_hidden(self):
        s=c.QueueModel(8,2,True);s.forward(1);s.restore()
        self.assertEqual([op for op,_ in s.pending],["save","write","hidden"])
        s.drain();self.assertEqual(s.h,2)

    def test_descriptor_values_not_borrowed_and_lastloop_batch_refused(self):
        spans=[(0,2)];g=c.regions(8,7,2,3,spans)
        spans[0]=(0,7);self.assertEqual(g[0][0],(0,0,6))
        with self.assertRaises(ValueError):c.QueueModel(8,7,True,4).forward(2)

    def test_reordered_stream_is_an_adverse_counterexample(self):
        s=c.QueueModel(8,8,True);s.forward(1);s.restore()
        # Incorrect restore-before-write ordering breaks final restoration.
        s.pending[-1],s.pending[1]=s.pending[1],s.pending[-1]
        s.drain()
        good=c.QueueModel(8,8,True);good.forward(1);good.restore();good.drain()
        self.assertNotEqual(s.bytes(),good.bytes())
