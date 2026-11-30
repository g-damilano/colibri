"""Native-profile mapping and owned-subprocess test; no actual Colibri or SDK."""
import contextlib, io, json, os, socket, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from setup_bridge import profile_to_config, main, native_setup_path
from gateway import ProcessEngine
from lifecycle import Controller
from host_acceptance import validate_config
from test_process import FAKE

class SetupBridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='colibri setup '); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.launcher=self.root/'coli'; self.launcher.touch()
        self.engine=self.root/'engine'; self.engine.touch()
        self.model=self.root/'Model with spaces'; self.model.mkdir(); (self.model/'config.json').write_text('{}')
        self.profile={'version':1,'status':'ready','launcher':str(self.launcher),'engine':str(self.engine),'model_dir':str(self.model),
            'backend':'vulkan','family':'qwen36','model':{'id':'qwen36-35b'},'env':{'COLI_VULKAN':'1'},'ctx':32768,'host':'0.0.0.0','port':8000,
            'args':['web','--model',str(self.model),'--host','0.0.0.0','--port','8000','--auto-tier','--ctx','32768']}
    def ports(self):
        with socket.socket() as a,socket.socket() as b:
            a.bind(('127.0.0.1',0));b.bind(('127.0.0.1',0));return a.getsockname()[1],b.getsockname()[1]
    def test_preserves_native_runtime_parameters_and_restricts_listener(self):
        cfg=profile_to_config(self.profile,model_id='my-model',gateway_port=8002,engine_port=8003)
        spec=cfg['models']['my-model']; args=spec['argv']
        self.assertEqual(args,[sys.executable,str(self.launcher),'serve','--model',str(self.model),'--host','127.0.0.1','--port','8003','--model-id','my-model','--auto-tier','--ctx','32768'])
        self.assertEqual(spec['env'],{'COLI_VULKAN':'1'});self.assertEqual(cfg['idle_ttl'],180)
        validate_config(cfg,'my-model')
    def test_cuda_profile_retains_gpu_and_tiering(self):
        self.profile.update(backend='cuda',env={})
        self.profile['args']+=['--gpu','auto']
        spec=profile_to_config(self.profile)['models']['colibri-qwen36-35b']
        self.assertIn('--auto-tier',spec['argv']);self.assertEqual(spec['argv'][spec['argv'].index('--gpu')+1],'auto')
    def test_refuse_unknown_or_sensitive_native_options(self):
        for key in ('COLI_API_KEY','HF_TOKEN','PATH','UNKNOWN_SETTING'):
            with self.subTest(key=key):
                self.profile['env'][key]='never-copy-this'
                with self.assertRaisesRegex(ValueError,'unsupported saved environment key') as ctx: profile_to_config(self.profile)
                self.assertNotIn('never-copy-this',str(ctx.exception));del self.profile['env'][key]
        self.profile['args']+=['--api-key','never-copy-this']
        with self.assertRaisesRegex(ValueError,'unsupported saved launcher option') as ctx: profile_to_config(self.profile)
        self.assertNotIn('never-copy-this',str(ctx.exception))
    def test_refuse_invalid_or_incomplete_profiles(self):
        for override in ({'version':2},{'status':'pending'},{'port':8004},{'ctx':2048},{'engine':str(self.root/'missing')},{'model_dir':str(self.root)},{'backend':'vulkan','env':{}},{'backend':'cuda','env':{}}):
            with self.subTest(override=override),self.assertRaises(ValueError): profile_to_config(dict(self.profile,**override))
        with self.assertRaises(ValueError): profile_to_config(self.profile,gateway_port=8000)
        with self.assertRaises(ValueError): profile_to_config(self.profile,model_id='bad id')
    def test_preview_and_no_overwrite_or_native_mutation(self):
        source=self.root/'setup.json'; source.write_text(json.dumps(self.profile)); original=source.read_bytes(); out=self.root/'config.json'
        args=['--setup',str(source),'--output',str(out)]
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(args+['--preview']),0);self.assertFalse(out.exists())
            self.assertEqual(main(args),0);created=out.read_bytes()
            self.assertEqual(main(args),2);self.assertEqual(out.read_bytes(),created)
            self.assertEqual(main(['--setup',str(source),'--output',str(source)]),2)
        self.assertEqual(source.read_bytes(),original);self.assertIn('colibri-qwen36-35b',json.loads(created)['models'])
    def test_locate_explicit_native_setup_home(self):
        with patch.dict(os.environ,{'COLI_SETUP_HOME':str(self.root)}): self.assertEqual(native_setup_path(),self.root/'setup.json')
    @unittest.skipIf(os.name=='nt','real Windows process containment requires host acceptance')
    def test_import_to_real_owned_subprocess(self):
        code='''import os,sys
assert os.environ['COLI_VULKAN']=='1'
assert sys.argv[1]=='serve'
assert sys.argv[sys.argv.index('--host')+1]=='127.0.0.1'
assert sys.argv[sys.argv.index('--ctx')+1]=='32768'
assert '--auto-tier' in sys.argv
port=sys.argv[sys.argv.index('--port')+1]; model=sys.argv[sys.argv.index('--model-id')+1]
sys.argv=['fixture',port,model]
'''+FAKE
        self.launcher.write_text(code)
        gp,ep=self.ports();cfg=profile_to_config(self.profile,model_id='mapped',gateway_port=gp,engine_port=ep,startup_timeout=5)
        with patch.dict(os.environ,{},clear=True):
            engine=ProcessEngine(cfg); ctl=Controller(cfg['models'],engine)
            try:
                ctl.load('mapped'); self.assertTrue(engine.ready('mapped')); ctl.unload();self.assertIsNone(engine.process)
            finally: ctl.unload()
