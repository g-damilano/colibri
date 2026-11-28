import unittest
from tools import dory_prefix_restore_g0 as g0


class PrefixRestoreG0Tests(unittest.TestCase):
    def test_interval_oracle_exhaustive_small_caps(self):
        for cap in range(1,18):
            for n in range(1,2*cap+1):
                for advance in range(2*cap+2):
                    got=g0.plan(cap,n,n+advance)
                    expanded=[r for a,b in got for r in range(a,b)]
                    want=sorted({t%cap for t in range(n,n+advance)}&set(range(min(n,cap))))
                    self.assertEqual(expanded,want)
                    self.assertLessEqual(len(got),2)

    def test_whole_KV_buffers_with_last_loop_alias_writers(self):
        for cap in(1,2,4,8,16):
            for n in sorted({1,cap-1 if cap>1 else 1,cap,cap+1,2*cap}):
                for advance in sorted({0,1,cap-1,cap,cap+1,2*cap+1}):
                    for aliases in(1,4):
                        r=g0.witness(cap,n,advance,aliases)
                        self.assertLessEqual(r["selected_rows"],r["original_rows"])

    def test_short_nonwrap_full_partial_and_wrap(self):
        self.assertEqual(g0.plan(1024,19,22),[])
        self.assertEqual(g0.plan(1024,1023,1026),[(0,2)])
        self.assertEqual(g0.plan(1024,1024,1027),[(0,3)])
        self.assertEqual(g0.plan(1024,1053,1056),[(29,32)])
        self.assertEqual(g0.plan(1024,2047,2050),[(0,2),(1023,1024)])
        self.assertEqual(g0.plan(1024,1053,2077),[(0,1024)])

    def test_invalid_uncertain_or_failed_admission_is_not_skip_permission(self):
        for kwargs in(dict(valid=False),dict(identity=False),dict(device_failed=True),dict(committed=False)):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):g0.plan(8,4,7,**kwargs)
        for args in((0,1,2),(4,5,4),(4,0,1),(True,1,1),(4,1,2147483648)):
            with self.subTest(args=args),self.assertRaises(ValueError):g0.plan(*args)

    def test_source_scope(self):
        r=g0.source_contract()
        self.assertTrue(r["current_dirty_restore_copies_all_saved_rows"])
        self.assertFalse(r["reclamation_or_valid_eviction"])
