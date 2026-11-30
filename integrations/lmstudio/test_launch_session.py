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
from unittest.mock import patch

from launch_session import find_lms, dependency_status, inspect, supervise, typecheck, port_available, main
from host_acceptance import request_json
from test_process import FAKE

ROOT=Path(__file__).resolve().parent

def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1',0)); return s.getsockname()[1]

def make_cfg(path):
    gp,ep=free_port(),free_port()
    while ep==gp: ep=free_port()
    cfg={'gateway_port':gp,'engine_port':ep,'startup_timeout':5,'request_timeout':10,'idle_ttl':180,
         'models':{'a':{'argv':[sys.executable,'-c',"import os,pathlib,sys; pathlib.Path(sys.argv[3]).write_text(str(os.getpid()))\n"+FAKE,str(ep),'a',str(path.parent/'engine.pid')]}}}
    path.write_text(json.dumps(cfg)); return cfg

def assert_engine_gone(test, directory):
    pid=int((directory/'engine.pid').read_text())
    with test.assertRaises(ProcessLookupError): os.kill(pid,0)

class SessionTests(unittest.TestCase):
    def test_cli_fallback_without_path_changes(self):
        with tempfile.TemporaryDirectory() as tmp, patch('launch_session.shutil.which',return_value=None):
            p=Path(tmp)/'.lmstudio'/'bin'/'lms.exe';p.parent.mkdir(parents=True);p.touch()
            self.assertEqual(find_lms(home=tmp,platform='nt'),str(p.resolve()))
            self.assertIsNone(find_lms(home=tmp,platform='posix'))
            self.assertEqual(find_lms(p,platform='nt'),str(p.resolve()))
            with self.assertRaises(ValueError):find_lms(Path(tmp)/'missing.exe',platform='nt')

    def test_preview_preserves_files_and_blocks_missing_sdk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); cfg=root/'config.json'; make_cfg(cfg); project=root/'plugin';project.mkdir();(project/'src').mkdir()
            (project/'package.json').write_text(json.dumps({'dependencies':{'@lmstudio/sdk':'1.4.0'},'devDependencies':{'typescript':'5.9.3'}}))
            before={p:p.read_bytes() for p in root.rglob('*') if p.is_file()}
            with patch('launch_session.find_lms',return_value=None),patch('launch_session.subprocess.Popen') as popen:
                _,_,r,_,_=inspect(cfg,project)
                self.assertFalse(r['ready_to_attempt_build']);self.assertIsNone(r['dependencies']['installed']['@lmstudio/sdk']);popen.assert_not_called()
            self.assertEqual(before,{p:p.read_bytes() for p in root.rglob('*') if p.is_file()})

    def test_exact_dependency_and_compiler_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'package.json').write_text(json.dumps({'dependencies':{'@lmstudio/sdk':'1.4.0'},'devDependencies':{'typescript':'5.9.3'}}))
            for name,version in [('@lmstudio/sdk','1.3.0'),('typescript','5.9.3')]:
                d=p/'node_modules'/name;d.mkdir(parents=True);(d/'package.json').write_text(json.dumps({'version':version}))
            self.assertFalse(dependency_status(p)['match']);self.assertFalse(dependency_status(p)['compiler_present'])
            (p/'node_modules/@lmstudio/sdk/package.json').write_text('{"version":"1.4.0"}')
            c=p/'node_modules/typescript/bin/tsc';c.parent.mkdir();c.touch()
            self.assertTrue(dependency_status(p)['match']);self.assertTrue(dependency_status(p)['compiler_present'])
            with patch('launch_session.subprocess.run',return_value=subprocess.CompletedProcess([],1)) as run:
                with self.assertRaisesRegex(RuntimeError,'typecheck failed'):typecheck(p,'node')
                self.assertEqual(run.call_args.args[0],['node',str(c),'--noEmit'])

    def test_occupied_port_never_spawns(self):
        with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
            cfg=make_cfg(Path(tmp)/'config.json');sock.bind(('127.0.0.1',cfg['engine_port']));sock.listen()
            self.assertFalse(port_available(cfg['engine_port']))
            with patch('launch_session.spawn') as spawn:
                self.assertEqual(supervise(['never'],['never'],cfg,['a'],Path(tmp)),1);spawn.assert_not_called()

    def test_failed_sdk_build_cannot_start_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'config.json';cfg=make_cfg(path)
            report={'ready_to_attempt_build':True}
            with patch('launch_session.inspect',return_value=(cfg,{'models':['a'],'gateway':'http://127.0.0.1:8001'},report,'lms','node')),patch('launch_session.write_snapshot'),patch('launch_session.typecheck',side_effect=RuntimeError('SDK typecheck failed')),patch('launch_session.supervise') as run:
                self.assertEqual(main([str(path),'--run']),2);run.assert_not_called()

    @unittest.skipUnless(os.name=='posix','POSIX subprocess control qualification only')
    def test_watcher_exit_unloads_real_owned_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); path=p/'config.json'; cfg=make_cfg(path)
            # Watcher stands in for lms dev: manually load then exit. Gateway must clean its owned engine.
            code='''import sys,urllib.request,json
req=urllib.request.Request('http://127.0.0.1:'+sys.argv[1]+'/runtime/load',data=b'{"model":"a"}',headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req,timeout=8) as r: assert json.load(r)['model']=='a'
'''
            try:
                self.assertEqual(supervise([sys.executable,str(ROOT/'gateway.py'),str(path)],[sys.executable,'-c',code,str(cfg['gateway_port'])],cfg,['a'],p,ready_timeout=5,drain_timeout=15),1)
                self.assertTrue(port_available(cfg['gateway_port']));self.assertTrue(port_available(cfg['engine_port']));assert_engine_gone(self,p)
            finally: pass

    @unittest.skipUnless(os.name=='posix','POSIX subprocess control qualification only')
    def test_operator_signal_stops_both_owned_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);path=p/'config.json';cfg=make_cfg(path);marker=p/'watcher-ready'
            child='''import sys,time,pathlib
pathlib.Path(sys.argv[1]).write_text('ready')
time.sleep(30)
'''
            code='''import json,sys,pathlib
from launch_session import supervise
p=pathlib.Path(sys.argv[1]);cfg=json.loads(p.read_text())
raise SystemExit(supervise([sys.executable,'gateway.py',str(p)],[sys.executable,'-c',sys.argv[2],sys.argv[3]],cfg,['a'],pathlib.Path(sys.argv[4]),ready_timeout=5,drain_timeout=15))
'''
            proc=subprocess.Popen([sys.executable,'-c',code,str(path),child,str(marker),str(p)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            try:
                until=time.monotonic()+8
                while not marker.exists() and proc.poll() is None and time.monotonic()<until:time.sleep(.05)
                self.assertTrue(marker.exists());status,body=request_json(cfg['gateway_port'],'/runtime/load',{'model':'a'},timeout=8);self.assertEqual((status,body['model']),(200,'a'))
                proc.send_signal(signal.SIGINT);out,_=proc.communicate(timeout=20);self.assertEqual(proc.returncode,0,out)
                self.assertIn('gateway reported successful cleanup',out);self.assertTrue(port_available(cfg['engine_port']));self.assertTrue(port_available(cfg['gateway_port']));assert_engine_gone(self,p)
            finally:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGTERM);proc.communicate(timeout=20)

if __name__=='__main__':unittest.main()
