"""Cold-start reservation, responsive status and cancellation experiments."""
import http.client
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from http.server import ThreadingHTTPServer
from gateway import Gateway, ProcessEngine
from lifecycle import Controller, Busy, RuntimeFault, RequestCancelled
from test_gateway import Engine, Upstream

class SlowEngine(Engine):
    def __init__(self, port):
        super().__init__(port)
        self.entered=threading.Event(); self.release=threading.Event(); self.stopped=threading.Event(); self.fail_stop=False
    def start(self, model):
        super().start(model); self.entered.set(); self.release.wait(3)
    def start_cancellable(self, model, cancelled):
        super().start(model); self.entered.set()
        while not self.release.wait(.01):
            if cancelled.is_set(): return
    def stop(self):
        self.stopped.set()
        if self.fail_stop: raise RuntimeError("cleanup failure")
        super().stop()

class StartupTests(unittest.TestCase):
    def setUp(self):
        self.up=ThreadingHTTPServer(('127.0.0.1',0),Upstream)
        self.e=SlowEngine(self.up.server_port); self.c=Controller(['a','b'],self.e)
        self.g=Gateway(('127.0.0.1',0),self.c,self.e)
        self.threads=[]; self.clients=[]
        for srv in (self.up,self.g):
            t=threading.Thread(target=srv.serve_forever,kwargs={'poll_interval':.02},daemon=True); t.start(); self.threads.append(t)
    def tearDown(self):
        self.e.release.set()
        for s in self.clients: s.close()
        for srv in (self.g,self.up): srv.shutdown(); srv.server_close()
        for t in self.threads: t.join(1)
    def raw_start(self,path='/v1/chat/completions'):
        body=json.dumps({'model':'a','stream':True,'messages':[{'role':'user','content':'hi'}]}).encode()
        s=socket.create_connection(('127.0.0.1',self.g.server_port),timeout=1)
        self.clients.append(s)
        s.sendall(b'POST '+path.encode()+b' HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: '+str(len(body)).encode()+b'\r\n\r\n'+body)
        self.assertTrue(self.e.entered.wait(1)); return s
    def call(self,path,body=None):
        c=http.client.HTTPConnection('127.0.0.1',self.g.server_port,timeout=.7)
        try:
            c.request('GET' if body is None else 'POST',path,None if body is None else json.dumps(body),{'Content-Type':'application/json'}); r=c.getresponse(); return r.status,json.loads(r.read())
        finally: c.close()
    def wait_unloaded(self):
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            if self.c.status()['state']=='unloaded': return
            time.sleep(.02)
        self.fail('engine did not return to unloaded')
    def test_status_visible_during_start(self):
        self.raw_start(); status,body=self.call('/health'); self.assertEqual(status,200); self.assertEqual(body['state'],'loading'); self.assertEqual(body['target_model'],'a')
    def test_concurrent_load_rejected_not_delayed(self):
        self.raw_start(); self.assertEqual(self.call('/runtime/load',{'model':'b'})[0],409); self.assertEqual(self.e.starts,1)
    def test_disconnect_during_cold_generation(self):
        s=self.raw_start(); s.close(); self.assertTrue(self.e.stopped.wait(1),'cancelled startup not cleaned'); self.wait_unloaded(); self.assertFalse(hasattr(self.up,'received'))
    def test_disconnect_during_manual_load(self):
        s=self.raw_start('/runtime/load'); s.close(); self.assertTrue(self.e.stopped.wait(1)); self.wait_unloaded()
    def test_unload_during_start_is_busy(self):
        self.raw_start(); self.assertEqual(self.call('/runtime/unload',{})[0],409); self.assertFalse(self.e.stopped.is_set())
    def test_cancelled_start_cleanup_failure_blocks_replacement(self):
        self.e.fail_stop=True; s=self.raw_start(); s.close()
        self.assertTrue(self.e.stopped.wait(1))
        deadline=time.monotonic()+1
        while self.c.status()['state']!='fault' and time.monotonic()<deadline: time.sleep(.02)
        self.assertEqual(self.c.status()['state'],'fault')
        self.assertEqual(self.call('/runtime/load',{'model':'b'})[0],503); self.assertEqual(self.e.starts,1)
        self.e.fail_stop=False; self.assertEqual(self.call('/runtime/unload',{})[0],200); self.wait_unloaded()
    def test_expiry_skips_reserved_transition(self):
        self.raw_start(); done=threading.Event(); result=[]
        def expire(): result.append(self.c.expire()); done.set()
        threading.Thread(target=expire,daemon=True).start()
        self.assertTrue(done.wait(.5),'expiry blocked behind start'); self.assertEqual(result,[False])
        self.assertFalse(self.e.stopped.is_set())
    def test_status_visible_during_stop(self):
        self.e.release.set(); self.c.load('a')
        original=self.e.stop; entered=threading.Event(); release=threading.Event()
        def slow_stop(): entered.set(); release.wait(2); original()
        self.e.stop=slow_stop; t=threading.Thread(target=self.c.unload,daemon=True); t.start()
        try:
            self.assertTrue(entered.wait(1)); status,body=self.call('/health')
            self.assertEqual(status,200); self.assertEqual(body['state'],'unloading')
            self.assertEqual(self.call('/runtime/load',{'model':'b'})[0],409)
        finally: release.set(); t.join(2)
        self.assertEqual(self.c.status()['state'],'unloaded')

@unittest.skipIf(os.name=='nt','Windows ownership needs real host validation')
class ColdProcessTests(unittest.TestCase):
    def test_cold_start_abort_terminates_subprocess(self):
        with tempfile.TemporaryDirectory() as d:
            marker=Path(d)/'started'
            with socket.socket() as reserve:
                reserve.bind(('127.0.0.1',0)); port=reserve.getsockname()[1]
            cfg={'engine_port':port,'startup_timeout':30,'models':{'a':{'argv':[sys.executable,'-c','import sys,time; from pathlib import Path; Path(sys.argv[1]).write_text("started"); time.sleep(30)',str(marker)]}}}
            e=ProcessEngine(cfg); c=Controller(['a'],e); g=Gateway(('127.0.0.1',0),c,e)
            t=threading.Thread(target=g.serve_forever,kwargs={'poll_interval':.02},daemon=True); t.start(); client=None
            try:
                body=b'{"model":"a","stream":true}'
                client=socket.create_connection(('127.0.0.1',g.server_port),timeout=2)
                client.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: '+str(len(body)).encode()+b'\r\n\r\n'+body)
                deadline=time.monotonic()+2
                while not marker.exists() and time.monotonic()<deadline: time.sleep(.02)
                self.assertTrue(marker.exists()); p=e.process; client.close(); client=None
                deadline=time.monotonic()+3
                while p.poll() is None and time.monotonic()<deadline: time.sleep(.02)
                self.assertIsNotNone(p.poll(),'cold startup process remains alive')
                deadline=time.monotonic()+2
                while e.process is not None and time.monotonic()<deadline: time.sleep(.02)
                self.assertIsNone(e.process); self.assertEqual(c.status()['state'],'unloaded')
            finally:
                if client: client.close()
                g.shutdown(); g.server_close(); t.join(1)
                if e.process: e.stop()
