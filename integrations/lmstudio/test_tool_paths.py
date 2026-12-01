import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import host_acceptance
from tool_paths import find_node


class ToolPathTests(unittest.TestCase):
    def test_explicit_node_without_path_changes_or_execution(self):
        before=dict(os.environ)
        with tempfile.TemporaryDirectory() as tmp:
            node=Path(tmp)/'node.exe'; node.touch()
            with patch('tool_paths.shutil.which',return_value=None):
                self.assertEqual(find_node(node),str(node.resolve()))
                self.assertIsNone(find_node())
                with self.assertRaises(ValueError): find_node(Path(tmp)/'absent.exe')
        self.assertEqual(dict(os.environ),before)

    def test_sdk_uses_explicit_node_and_local_compiler_without_npm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); project=root/'plugin-overlay'
            sdk=project/'node_modules/@lmstudio/sdk/package.json'
            sdk.parent.mkdir(parents=True); sdk.write_text('{"version":"1.4.0"}')
            (project/'package.json').write_text('{"dependencies":{"@lmstudio/sdk":"1.4.0"}}')
            tsc=project/'node_modules/typescript/bin/tsc';tsc.parent.mkdir(parents=True);tsc.touch()
            node=root/'node.exe';node.touch()
            with patch.object(host_acceptance,'ROOT',root),patch('host_acceptance.shutil.which',return_value=None),patch('host_acceptance.subprocess.run',return_value=subprocess.CompletedProcess([],0)) as run:
                result=host_acceptance.sdk_check(True,node)
                self.assertEqual(result['typecheck'],'PASS')
                self.assertFalse(result['npm_found'])
                self.assertEqual(run.call_args.args[0],[str(node.resolve()),str(tsc),'--noEmit'])


if __name__=='__main__': unittest.main()
