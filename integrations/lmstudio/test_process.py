import os, socket, sys, unittest
from gateway import ProcessEngine
from lifecycle import Controller, RuntimeFault

FAKE='''import sys,json
from http.server import BaseHTTPRequestHandler,HTTPServer
class H(BaseHTTPRequestHandler):
 def log_message(self,*args): pass
 def do_GET(self):
  b=json.dumps({'data':[{'id':sys.argv[2]}]}).encode(); self.send_response(200); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
HTTPServer(('127.0.0.1',int(sys.argv[1])),H).serve_forever()
'''
@unittest.skipIf(os.name=='nt','Windows process containment is unverified')
class ProcessTests(unittest.TestCase):
 def port(self):
  with socket.socket() as s: s.bind(('127.0.0.1',0)); return s.getsockname()[1]
 def controller(self,port):
  cfg={'engine_port':port,'startup_timeout':5,'models':{'a':{'argv':[sys.executable,'-c',FAKE,str(port),'a']}}}
  engine=ProcessEngine(cfg); return Controller(['a'],engine),engine
 def test_real_process_lifecycle(self):
  c,e=self.controller(self.port())
  try:
   c.load('a'); self.assertTrue(e.ready('a')); c.unload(); self.assertIsNone(e.process)
  finally: c.unload()
 def test_refuse_occupied_port(self):
  with socket.socket() as s:
   s.bind(('127.0.0.1',0)); s.listen(); c,e=self.controller(s.getsockname()[1]);
   with self.assertRaises(RuntimeFault): c.load('a')
   self.assertIsNone(e.process); self.assertEqual(c.status()['state'],'unloaded')

# Test the full gateway -> HTTP subprocess -> client-abort -> process cleanup path.
@unittest.skipIf(os.name=='nt','Windows process containment is unverified')
class ProcessCancellationTests(unittest.TestCase):
 def test_prefill_abort_terminates_owned_process(self):
  import json, tempfile, threading, time
  from pathlib import Path
  from gateway import Gateway
  from http.server import HTTPServer
  with tempfile.TemporaryDirectory() as tmp:
   marker=Path(tmp)/'entered'
   code=FAKE.replace('HTTPServer((\'127.0.0.1\',int(sys.argv[1])),H).serve_forever()', ''' def do_POST(self):
  self.rfile.read(int(self.headers['Content-Length']))
  from pathlib import Path
  import time
  Path(sys.argv[3]).write_text('entered')
  time.sleep(30)
HTTPServer(('127.0.0.1',int(sys.argv[1])),H).serve_forever()''')
   with socket.socket() as reserve:
    reserve.bind(('127.0.0.1',0)); port=reserve.getsockname()[1]
   cfg={'engine_port':port,'startup_timeout':5,'request_timeout':30,'models':{'a':{'argv':[sys.executable,'-c',code,str(port),'a',str(marker)]}}}
   engine=ProcessEngine(cfg); controller=Controller(['a'],engine)
   g=Gateway(('127.0.0.1',0),controller,engine)
   t=threading.Thread(target=g.serve_forever,kwargs={'poll_interval':.02},daemon=True); t.start()
   client=None
   try:
    controller.load('a'); process=engine.process
    body=json.dumps({'model':'a','stream':True,'messages':[{'role':'user','content':'hi'}]}).encode()
    client=socket.create_connection(('127.0.0.1',g.server_port),timeout=3)
    client.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: '+str(len(body)).encode()+b'\r\n\r\n'+body)
    deadline=time.monotonic()+3
    while not marker.exists() and time.monotonic()<deadline: time.sleep(.02)
    self.assertTrue(marker.exists(),'upstream must enter prefill before abort')
    client.close(); client=None
    deadline=time.monotonic()+3
    while time.monotonic()<deadline:
     if process.poll() is not None and controller.status()['state']=='unloaded': break
     time.sleep(.02)
    self.assertIsNotNone(process.poll(),'owned subprocess was not terminated')
    self.assertIsNone(engine.process)
    self.assertEqual(controller.status()['state'],'unloaded')
    with socket.socket() as check: self.assertNotEqual(check.connect_ex(('127.0.0.1',port)),0)
   finally:
    if client is not None: client.close()
    g.shutdown(); g.server_close(); t.join(1)
    if engine.process is not None: engine.stop()

@unittest.skipIf(os.name=='nt','POSIX reuse semantics only')
class ProcessPortReuseTests(unittest.TestCase):
 def test_immediate_restart_same_port_after_http(self):
  with socket.socket() as s: s.bind(('127.0.0.1',0)); port=s.getsockname()[1]
  cfg={'engine_port':port,'startup_timeout':5,'models':{m:{'argv':[sys.executable,'-c',FAKE,str(port),m]} for m in ('a','b')}}
  e=ProcessEngine(cfg); c=Controller(['a','b'],e)
  try:
   c.load('a'); first=e.process; c.load('b')
   self.assertIsNotNone(first.poll()); self.assertIsNot(e.process,first); self.assertTrue(e.ready('b'))
  finally: c.unload()
 def test_refuse_reuseaddr_active_listener(self):
  with socket.socket() as s:
   s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(('127.0.0.1',0)); s.listen();port=s.getsockname()[1]
   e=ProcessEngine({'engine_port':port,'models':{'a':{'argv':[sys.executable,'-c','raise RuntimeError("must not launch")']}}})
   c=Controller(['a'],e)
   with self.assertRaises(RuntimeFault): c.load('a')
   self.assertIsNone(e.process)
