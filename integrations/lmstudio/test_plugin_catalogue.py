"""Offline catalogue preparation tests. No model is loaded by the preparation path."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from prepare_plugin import build_snapshot, render_snapshot, write_snapshot, main

class CatalogueTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.target=self.root/'catalogue.generated.ts'
        self.cfg={'gateway_port':8123,'engine_port':8124,'models':{
            'auto':{'argv':['secret-executable','private-path'],'env':{'TOKEN':'secret-value'}},
            'org/model:Q4':{'argv':['another-private-path']}}}

    def test_exact_ids_distinct_from_auto_and_no_private_payload(self):
        snap=build_snapshot(self.cfg)
        self.assertEqual(snap['gateway'],'http://127.0.0.1:8123')
        self.assertEqual(snap['models'],['auto','org/model:Q4'])
        content=render_snapshot(snap)
        for value in ('secret-executable','private-path','secret-value','another-private-path','TOKEN'):
            self.assertNotIn(value,content)
        self.assertIn('org/model:Q4',content)

    def test_refuse_invalid_catalogue_and_ports(self):
        for cfg in ({},{'gateway_port':True,'models':{'a':{}}}, {'gateway_port':0,'models':{'a':{}}},
                    {'gateway_port':8001,'models':{}},{'gateway_port':8001,'models':{' a':{}}},
                    {'gateway_port':8001,'models':{'bad\nID':{}}},{'gateway_port':8001,'models':{'x':[]}},
                    {'gateway_port':8001,'engine_port':8001,'models':{'x':{}}}):
            with self.subTest(cfg=cfg),self.assertRaises(ValueError): build_snapshot(cfg)

    def test_generated_content_escapes_arbitrary_text(self):
        id='a";throw new Error("injected"); //'
        snap=build_snapshot({'gateway_port':8001,'models':{id:{}}})
        content=render_snapshot(snap)
        self.assertIn(json.dumps(id,ensure_ascii=True),content)

    def test_write_idempotent_and_refuse_non_generated_target(self):
        first=render_snapshot(build_snapshot(self.cfg))
        self.assertTrue(write_snapshot(self.target,first))
        self.assertFalse(write_snapshot(self.target,first))
        self.target.write_text('// handmade config\n')
        with self.assertRaises(ValueError):write_snapshot(self.target,first)
        self.assertEqual(self.target.read_text(),'// handmade config\n')

    def test_preview_apply_refresh_preserve_source(self):
        source=self.root/'config.json'; source.write_text(json.dumps(self.cfg)); original=source.read_bytes()
        with patch('prepare_plugin.TARGET',self.target),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(source)]),0);self.assertFalse(self.target.exists())
            self.assertEqual(main([str(source),'--apply']),0);self.assertIn('org/model:Q4',self.target.read_text())
            self.assertEqual(source.read_bytes(),original)
            self.cfg['models']={'new-model':{}};source.write_text(json.dumps(self.cfg))
            self.assertEqual(main([str(source),'--apply']),0);self.assertIn('new-model',self.target.read_text());self.assertNotIn('org/model:Q4',self.target.read_text())

    def test_refuse_symlink(self):
        other=self.root/'other';other.write_text('untouched')
        try:self.target.symlink_to(other)
        except OSError:self.skipTest('symlink unsupported')
        with self.assertRaises(ValueError):write_snapshot(self.target,render_snapshot(build_snapshot(self.cfg)))
        self.assertEqual(other.read_text(),'untouched')
