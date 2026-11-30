import unittest, threading, http.client, json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from gateway import Gateway
from lifecycle import Controller

SSE=b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n'
class Upstream(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_POST(self):
        self.server.received=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.send_response(200); self.send_header('Content-Type','text/event-stream'); self.end_headers(); self.wfile.write(SSE)
class Engine:
    def __init__(self, port): self.port=port; self.running=False; self.starts=0
    def start(self,model): self.running=True; self.starts+=1
    def stop(self): self.running=False
    def ready(self,model): return self.running
    def connection(self): return http.client.HTTPConnection('127.0.0.1',self.port,timeout=3)
    def headers(self): return {}
class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.up=ThreadingHTTPServer(('127.0.0.1',0),Upstream); self.engine=Engine(self.up.server_port)
        self.controller=Controller(['a','b'],self.engine); self.g=Gateway(('127.0.0.1',0),self.controller,self.engine)
        for srv in (self.up,self.g): threading.Thread(target=srv.serve_forever,daemon=True).start()
    def tearDown(self):
        for srv in (self.g,self.up): srv.shutdown(); srv.server_close()
    def call(self,path,body=None):
        c=http.client.HTTPConnection('127.0.0.1',self.g.server_port,timeout=3)
        try:
            c.request('GET' if body is None else 'POST',path,None if body is None else json.dumps(body),{'Content-Type':'application/json'}); r=c.getresponse(); return r.status,r.getheader('Content-Type'),r.read()
        finally: c.close()
    def test_catalogue_without_load(self):
        status,_,raw=self.call('/v1/models'); self.assertEqual(status,200); self.assertEqual([x['id'] for x in json.loads(raw)['data']],['a','b']); self.assertEqual(self.engine.starts,0)
    def test_jit_sse_and_reuse(self):
        body={'model':'a','stream':True,'messages':[{'role':'user','content':'hi'}],'temperature':.7}
        status,ct,raw=self.call('/v1/chat/completions',body); self.assertEqual((status,ct,raw),(200,'text/event-stream',SSE)); self.assertEqual(self.up.received,body); self.call('/v1/chat/completions',body); self.assertEqual(self.engine.starts,1)
    def test_manual_management(self):
        self.assertEqual(self.call('/runtime/load',{'model':'b'})[0],200); self.assertEqual(self.call('/runtime/unload',{})[0],200); self.assertFalse(self.engine.running)
    def test_invalid_model(self): self.assertEqual(self.call('/v1/chat/completions',{'model':'x'})[0],404); self.assertEqual(self.engine.starts,0)
if __name__=='__main__': unittest.main()
