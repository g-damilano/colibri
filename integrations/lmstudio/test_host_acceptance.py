"""Test acceptance instrumentation itself, not Windows, Colibri or LM Studio."""
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch
from host_acceptance import descendants, surviving_identities, validate_config, main, run_live, sdk_check
from test_process import FAKE

# A disposable subprocess with the same HTTP paths as the real engine.
SERVER=FAKE.replace("HTTPServer(('127.0.0.1',int(sys.argv[1])),H).serve_forever()",''' def do_POST(self):
  req=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
  if req['model']!=sys.argv[2]: self.send_error(400);return
  payload=b'data: '+json.dumps({'choices':[{'index':0,'delta':{'content':'private fixture output'},'finish_reason':None}]}).encode()+b'\\n\\n'
  payload+=b'data: '+json.dumps({'choices':[{'index':0,'delta':{},'finish_reason':'stop'}]}).encode()+b'\\n\\ndata: [DONE]\\n\\n'
  self.send_response(200); self.send_header('Content-Type','text/event-stream');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
HTTPServer(('127.0.0.1',int(sys.argv[1])),H).serve_forever()''')

def config():
    with socket.socket() as a, socket.socket() as b:
        a.bind(('127.0.0.1',0)); b.bind(('127.0.0.1',0)); ap=a.getsockname()[1];bp=b.getsockname()[1]
    return {'engine_port':ap,'gateway_port':bp,'idle_ttl':180,'startup_timeout':5,'request_timeout':3,
            'models':{m:{'argv':[sys.executable,'-c',SERVER,str(ap),m]} for m in ('a','b')}}

class HostAcceptanceTests(unittest.TestCase):
    def test_process_identity_not_pid_only(self):
        table={1:(0,'root'),2:(1,'child'),3:(2,'grandchild'),4:(0,'unrelated')}
        owned=descendants(table,1)
        self.assertEqual(owned,{1:'root',2:'child',3:'grandchild'})
        self.assertEqual(surviving_identities(owned,{2:(0,'reused pid'),3:(0,'grandchild')}),[3])
        self.assertIsNone(surviving_identities(owned,None))
        self.assertIsNone(descendants(table,99))

    def test_missing_or_wrong_config_refused(self):
        cfg=config()
        with self.assertRaises(ValueError):validate_config(cfg,'not-allowed')
        cfg['gateway_port']=cfg['engine_port']
        with self.assertRaises(ValueError):validate_config(cfg,'a')

    def test_preflight_never_starts_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'config.json'; out=Path(tmp)/'receipt.json'; p.write_text(json.dumps(config()))
            with patch('host_acceptance.run_live',side_effect=AssertionError('preflight must not start live arm')) as live:
                self.assertEqual(main(['--config',str(p),'--model','a','--receipt',str(out)]),0)
                live.assert_not_called()
            r=json.loads(out.read_text());self.assertEqual(r['mode'],'PREFLIGHT');self.assertEqual(r['cases'],[])
            self.assertNotIn('argv',out.read_text())
            with self.assertRaises(FileExistsError):main(['--config',str(p),'--model','a','--receipt',str(out)])

    def test_no_sdk_typecheck_does_not_install(self):
        with patch('host_acceptance.shutil.which',return_value=None),patch('host_acceptance.subprocess.run',side_effect=AssertionError('must not invoke installer')) as process:
            self.assertEqual(sdk_check(True)['typecheck'],'BLOCKED');process.assert_not_called()

    def test_occupied_port_refusal(self):
        cfg=config(); receipt={'cases':[]}
        with socket.socket() as s:
            s.bind(('127.0.0.1',0));s.listen();cfg['engine_port']=s.getsockname()[1]
            run_live(cfg,'a',1,receipt)
            self.assertEqual(receipt['cases'][0]['result'],'FAIL');self.assertEqual(receipt['engine_starts'],[])
            self.assertEqual(s.getsockopt(socket.SOL_SOCKET,socket.SO_ACCEPTCONN),1)

    @unittest.skipIf(os.name=='nt','Live Windows process handling requires host validation')
    def test_consolidated_run_with_disposable_subprocess(self):
        cfg=config(); receipt={'cases':[]}; run_live(cfg,'a',.8,receipt,'b')
        self.assertFalse([c for c in receipt['cases'] if c['result']=='FAIL'],receipt['cases'])
        self.assertEqual([s['model'] for s in receipt['engine_starts']],['a','a','a','b'])
        self.assertEqual(len(receipt['engine_stops']),4)
        self.assertTrue(all(s['root_exited'] and s['observed_survivors']==[] for s in receipt['engine_stops']))
        self.assertTrue(receipt['cleanup_confirmed_by_controller'])
        self.assertEqual(receipt['lmstudio_gui_gate'],'UNVERIFIED')
        self.assertTrue(receipt['physical_vram_gate'].startswith('UNVERIFIED'))
        self.assertNotIn('private fixture output',json.dumps(receipt))
        self.assertNotIn('Reply with a short greeting.',json.dumps(receipt))
        self.assertEqual({c['id'] for c in receipt['cases'] if c['result']=='BLOCKED'},{'H07','H08','H09','H11'})
