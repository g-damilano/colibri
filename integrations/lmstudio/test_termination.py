"""Discriminate incomplete responses, abort and confirmed cleanup from success."""
import http.client
import json
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from gateway import Gateway
from lifecycle import Controller
from test_gateway import Engine, SSE

class TerminationUpstream(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        mode=self.server.mode
        self.server.entered.set()
        if mode=='prefill':
            self.server.release.wait(4)
        if mode=='reject':
            self.send_response(400); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b'{"error":"bad request"}'); return
        if mode=='short_json':
            self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length','100'); self.end_headers(); self.wfile.write(b'{"partial":'); return
        self.send_response(200); self.send_header('Content-Type','text/event-stream'); self.end_headers()
        try:
            if mode in ('decode','truncated'):
                self.wfile.write(SSE.split(b'data: [DONE]')[0]); self.wfile.flush(); self.server.sent.set()
                if mode=='decode': self.server.release.wait(4)
            else: self.wfile.write(SSE)
        except OSError: pass

class TrackingEngine(Engine):
    def __init__(self,port):
        super().__init__(port); self.stopped=threading.Event(); self.fail_stop=False
    def stop(self):
        self.stopped.set()
        if self.fail_stop: raise RuntimeError('cleanup failed')
        super().stop()

class TerminationTests(unittest.TestCase):
    def setUp(self):
        self.up=ThreadingHTTPServer(('127.0.0.1',0),TerminationUpstream)
        self.up.mode='normal'; self.up.entered=threading.Event(); self.up.release=threading.Event(); self.up.sent=threading.Event()
        self.engine=TrackingEngine(self.up.server_port); self.controller=Controller(['a','b'],self.engine)
        self.g=Gateway(('127.0.0.1',0),self.controller,self.engine)
        self.threads=[]
        for srv in (self.up,self.g):
            t=threading.Thread(target=srv.serve_forever,kwargs={'poll_interval':.02},daemon=True); t.start(); self.threads.append(t)
    def tearDown(self):
        self.up.release.set()
        for srv in (self.g,self.up): srv.shutdown(); srv.server_close()
        for t in self.threads: t.join(1)
    def body(self,model='a',stream=True): return json.dumps({'model':model,'stream':stream,'messages':[{'role':'user','content':'hi'}]})
    def call(self,model='a',stream=True):
        c=http.client.HTTPConnection('127.0.0.1',self.g.server_port,timeout=2)
        try:
            c.request('POST','/v1/chat/completions',self.body(model,stream),{'Content-Type':'application/json'}); r=c.getresponse(); return r.status,r.read()
        finally: c.close()
    def disconnect(self,mode):
        self.up.mode=mode
        s=socket.create_connection(('127.0.0.1',self.g.server_port),timeout=2)
        body=self.body().encode()
        s.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: '+str(len(body)).encode()+b'\r\n\r\n'+body)
        self.assertTrue(self.up.entered.wait(1))
        if mode=='decode': self.assertTrue(self.up.sent.wait(1))
        s.close()
        self.assertTrue(self.engine.stopped.wait(1.5),'client abort did not initiate owned-engine cleanup promptly')
    def wait_state(self,wanted):
        deadline=time.monotonic()+1.5
        while time.monotonic()<deadline:
            s=self.controller.status()
            if s['state']==wanted and s['active']==0: return
            time.sleep(.02)
        self.fail(f'expected {wanted}, got {self.controller.status()}')
    def test_abort_silent_prefill(self):
        self.disconnect('prefill'); self.wait_state('unloaded')
    def test_abort_during_decode(self):
        self.disconnect('decode'); self.wait_state('unloaded')
    def test_truncated_sse_cannot_reuse_engine(self):
        self.up.mode='truncated'; self.call(); self.wait_state('unloaded'); self.assertTrue(self.engine.stopped.is_set())
        self.up.mode='normal'; self.assertEqual(self.call(),(200,SSE)); self.assertEqual(self.engine.starts,2)
    def test_truncated_json_cannot_reuse_engine(self):
        self.up.mode='short_json'; self.call(stream=False); self.wait_state('unloaded')
    def test_explicit_rejection_keeps_model(self):
        self.up.mode='reject'; self.assertEqual(self.call()[0],400); self.wait_state('idle'); self.assertFalse(self.engine.stopped.is_set())
    def test_failed_abort_cleanup_blocks_new_model(self):
        self.engine.fail_stop=True; self.up.mode='truncated'; self.call(); self.wait_state('fault'); self.assertEqual(self.call('b')[0],503); self.assertEqual(self.engine.starts,1)

if __name__=='__main__': unittest.main()
