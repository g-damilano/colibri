import unittest
from lifecycle import Controller, Busy, UnknownModel, RuntimeFault

class Fake:
    def __init__(self): self.running=False; self.started=[]; self.stops=0; self.fail=False; self.stop_fail=False
    def start(self, model):
        self.started.append(model)
        self.running=True
        if self.fail: raise RuntimeError('failed to start')
    def stop(self):
        self.stops+=1
        if self.stop_fail: raise RuntimeError('stop failed')
        self.running=False
    def ready(self, model): return self.running

class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.now=0; self.f=Fake(); self.c=Controller(['a','b'], self.f, ttl=3, clock=lambda:self.now)
    def test_jit_and_reuse(self):
        self.assertEqual(self.c.status()['state'],'unloaded')
        with self.c.lease('a'): self.assertEqual(self.c.status()['active'],1)
        with self.c.lease('a'): pass
        self.assertEqual(self.f.started,['a'])
    def test_ttl_from_completion(self):
        with self.c.lease('a'):
            self.now=100; self.assertFalse(self.c.expire())
        self.now=102.99; self.assertFalse(self.c.expire())
        self.now=103; self.assertTrue(self.c.expire()); self.assertFalse(self.f.running)
    def test_active_lease_blocks_eviction(self):
        with self.c.lease('a'):
            with self.assertRaises(Busy): self.c.load('b')
            with self.assertRaises(Busy): self.c.unload()
            with self.assertRaises(Busy):
                with self.c.lease('a'): pass
        self.c.load('b'); self.assertEqual(self.f.started,['a','b']); self.assertEqual(self.f.stops,1)
    def test_explicit_load_and_unload(self):
        self.c.load('a'); self.c.unload(); self.assertEqual(self.c.status()['state'],'unloaded')
    def test_unknown_model_has_no_side_effect(self):
        with self.assertRaises(UnknownModel): self.c.load('unknown')
        self.assertEqual(self.f.started,[])
    def test_failed_start_cleanup_and_retry(self):
        self.f.fail=True
        with self.assertRaises(RuntimeFault): self.c.load('a')
        self.assertFalse(self.f.running); self.f.fail=False
        with self.c.lease('a'): pass
        self.assertEqual(self.c.status()['state'],'idle')
    def test_stop_failure_blocks_replacement(self):
        self.c.load('a'); self.f.stop_fail=True
        with self.assertRaises(RuntimeFault): self.c.load('b')
        self.assertEqual(self.f.started,['a']); self.assertEqual(self.c.status()['state'],'fault')
        self.f.stop_fail=False; self.c.unload(); self.c.load('b')
    def test_exception_releases_lease(self):
        with self.assertRaises(ValueError):
            with self.c.lease('a'): raise ValueError('client error')
        self.assertEqual(self.c.status()['active'],0)
    def test_dead_engine_reloads(self):
        self.c.load('a'); self.f.running=False
        with self.c.lease('a'): pass
        self.assertEqual(self.f.started,['a','a'])
    def test_expire_never_loaded(self): self.assertFalse(self.c.expire())

if __name__=='__main__': unittest.main()
