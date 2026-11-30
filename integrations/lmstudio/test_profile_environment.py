"""Regression: a saved backend must reach the engine subprocess."""
import os, socket, sys, unittest
from unittest.mock import patch, MagicMock
from gateway import ProcessEngine
from lifecycle import Controller
from test_process import FAKE

class ProfileEnvironmentTests(unittest.TestCase):
    def port(self):
        with socket.socket() as s:
            s.bind(('127.0.0.1',0)); return s.getsockname()[1]
    @unittest.skipIf(os.name=='nt','real Windows process containment requires host acceptance')
    def test_saved_vulkan_default_reaches_owned_engine(self):
        port=self.port()
        code='import os; assert os.environ.get("COLI_VULKAN")=="1"\n'+FAKE
        cfg={'engine_port':port,'startup_timeout':4,'models':{'a':{'argv':[sys.executable,'-c',code,str(port),'a'],'env':{'COLI_VULKAN':'1'}}}}
        with patch.dict(os.environ,{},clear=True):
            e=ProcessEngine(cfg); c=Controller(['a'],e)
            try:
                c.load('a'); self.assertTrue(e.ready('a'))
            finally: c.unload()
    def test_explicit_operator_environment_overrides_saved_default(self):
        p=MagicMock(); p.poll.return_value=None
        cfg={'engine_port':self.port(),'models':{'a':{'argv':[sys.executable,'-c','pass'],'env':{'COLI_VULKAN':'1'}}}}
        e=ProcessEngine(cfg)
        with patch.dict(os.environ,{'COLI_VULKAN':'0'},clear=True), patch('gateway.subprocess.Popen',return_value=p) as spawn, patch.object(e,'ready',return_value=True):
            e.start('a')
        self.assertEqual(spawn.call_args.kwargs['env']['COLI_VULKAN'],'0')
