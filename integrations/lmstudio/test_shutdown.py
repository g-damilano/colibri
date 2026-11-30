"""Disposable gateway-process shutdown experiments. No real model weights."""
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

ROOT=Path(__file__).resolve().parent
FAKE=r'''
import json,os,sys,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
port,model,marker,phase=sys.argv[1:]
Path(marker+'.pid').write_text(str(os.getpid()))
if phase=='loading':
 Path(marker+'.phase').write_text('loading'); time.sleep(60)
class H(BaseHTTPRequestHandler):
 def log_message(self,*args): pass
 def do_GET(self):
  b=json.dumps({'data':[{'id':model}]}).encode(); self.send_response(200); self.send_header('Content-Length',str(len(b))); self.end_headers();self.wfile.write(b)
 def do_POST(self):
  self.rfile.read(int(self.headers['Content-Length']))
  if phase=='decode':
   self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers();self.wfile.write(b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n');self.wfile.flush()
  Path(marker+'.phase').write_text(phase)
  time.sleep(60)
HTTPServer(('127.0.0.1',int(port)),H).serve_forever()
'''

def free_ports():
    with socket.socket() as a,socket.socket() as b:
        a.bind(('127.0.0.1',0)); b.bind(('127.0.0.1',0))
        return a.getsockname()[1],b.getsockname()[1]

def until(fn, timeout=5):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if fn(): return True
        time.sleep(.025)
    return False

def live(pid):
    try: os.kill(pid,0)
    except ProcessLookupError: return False
    # An orphaned zombie is not running inference; it cannot own memory/listeners.
    try: return Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1][0]!='Z'
    except (OSError,IndexError): return True

@unittest.skipUnless(os.name=='posix','POSIX signal and process experiments; Windows gate separate')
class ShutdownTests(unittest.TestCase):
    def check_phase(self,phase,signum):
        with tempfile.TemporaryDirectory() as d:
            marker=str(Path(d)/'engine'); gp,ep=free_ports()
            cfg={'gateway_port':gp,'engine_port':ep,'startup_timeout':30,'request_timeout':45,'idle_ttl':0,
                'models':{'a':{'argv':[sys.executable,'-c',FAKE,str(ep),'a',marker,phase]}}}
            path=Path(d)/'config.json';path.write_text(json.dumps(cfg))
            with (Path(d)/'gateway.log').open('w+') as log:
                p=subprocess.Popen([sys.executable,str(ROOT/'gateway.py'),str(path)],stdout=log,stderr=log,start_new_session=True)
                client=None; pid=None
                try:
                    def status():
                        c=http.client.HTTPConnection('127.0.0.1',gp,timeout=.25)
                        try: c.request('GET','/health');return c.getresponse().status==200
                        except OSError: return False
                        finally: c.close()
                    self.assertTrue(until(status),'gateway failed to listen')
                    if phase=='idle':
                        c=http.client.HTTPConnection('127.0.0.1',gp,timeout=5)
                        try:
                            c.request('POST','/runtime/load',b'{"model":"a"}',{'Content-Type':'application/json'});self.assertEqual(c.getresponse().status,200)
                        finally: c.close()
                    else:
                        client=socket.create_connection(('127.0.0.1',gp),timeout=2)
                        body=b'{"model":"a","stream":true}'
                        client.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: '+str(len(body)).encode()+b'\r\n\r\n'+body)
                        self.assertTrue(until(lambda: Path(marker+'.phase').is_file()),'engine phase not reached')
                    pid=int(Path(marker+'.pid').read_text());self.assertTrue(live(pid))
                    # The client deliberately remains connected until the gateway exits.
                    p.send_signal(signum);p.wait(timeout=10)
                    self.assertTrue(until(lambda: not live(pid),2),'owned engine still running after gateway exit')
                    self.assertEqual(p.returncode,0,'clean shutdown must return success')
                finally:
                    if client: client.close()
                    if p.poll() is None: p.kill();p.wait(timeout=5)
                    if pid is None and Path(marker+'.pid').exists(): pid=int(Path(marker+'.pid').read_text())
                    if pid and live(pid):
                        # This PID came from a unique disposable fixture in our own temp directory.
                        os.kill(pid,signal.SIGKILL)
    def test_interrupt_idle(self): self.check_phase('idle',signal.SIGINT)
    def test_interrupt_loading(self): self.check_phase('loading',signal.SIGINT)
    def test_interrupt_prefill(self): self.check_phase('prefill',signal.SIGINT)
    def test_interrupt_decode(self): self.check_phase('decode',signal.SIGINT)
    def test_terminate_idle(self): self.check_phase('idle',signal.SIGTERM)
    def test_terminate_prefill(self): self.check_phase('prefill',signal.SIGTERM)
