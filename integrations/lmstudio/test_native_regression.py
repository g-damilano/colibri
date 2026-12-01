import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from native_regression import instances, main, native_stream


class Response(io.BytesIO):
    status = 200
    headers = {'Content-Type': 'text/event-stream'}


class NativeRegressionTests(unittest.TestCase):
    def test_exact_instance_ids_not_model_keys(self):
        rows = [{'key': 'resource', 'loaded_instances': [{'id': 'owned-1'}]},
                {'key': 'other', 'loaded_instances': [{'id': 'untouched-2'}]}]
        self.assertEqual(instances(rows), {'owned-1', 'untouched-2'})

    def test_complete_stream_metrics_contain_no_generated_text(self):
        response = Response(b'data: {"choices":[{"delta":{"content":"PRIVATE_FIXTURE"},'
                            b'"finish_reason":null}]}\n\n'
                            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                            b'data: [DONE]\n\n')
        with patch('native_regression.urllib.request.urlopen', return_value=response):
            result = native_stream('http://127.0.0.1:1234', 'fixture-key', 'owned-1')
        self.assertTrue(result['done'] and result['finish'])
        self.assertEqual(result['output_chunks'], 1)
        self.assertNotIn('PRIVATE_FIXTURE', str(result))
        self.assertNotIn('fixture-key', str(result))

    def test_missing_terminal_is_not_success(self):
        with patch('native_regression.urllib.request.urlopen', return_value=Response(
                b'data: {"choices":[{"delta":{"content":"partial"},"finish_reason":"stop"}]}\n\n')):
            with self.assertRaises(RuntimeError):
                native_stream('http://127.0.0.1:1234', 'fixture-key', 'owned-1')

    def test_error_event_is_not_success(self):
        with patch('native_regression.urllib.request.urlopen', return_value=Response(
                b'data: {"error":{"message":"fixture"}}\n\n')):
            with self.assertRaises(RuntimeError):
                native_stream('http://127.0.0.1:1234', 'fixture-key', 'owned-1')

    def test_existing_native_instance_is_not_evicted(self):
        rows = {'models': [{'key': 'resource', 'type': 'llm',
                            'loaded_instances': [{'id': 'preexisting'}]}]}
        with tempfile.TemporaryDirectory() as tmp:
            key = Path(tmp)/'key.private'; key.write_text('fixture-key')
            receipt = Path(tmp)/'receipt.json'
            argv = ['native_regression.py', '--model', 'resource', '--lms', 'unused',
                    '--key-file', str(key), '--receipt', str(receipt), '--run']
            with patch('sys.argv', argv), patch('native_regression.urllib.request.urlopen',
                    side_effect=lambda *a, **k: Response(json.dumps(rows).encode())), patch(
                    'native_regression.subprocess.run', return_value=subprocess.CompletedProcess(
                    [], 0, stdout=b'fixture runtimes')) as run, patch(
                    'builtins.print'):
                self.assertEqual(main(), 1)
                for call in run.call_args_list:
                    self.assertEqual(call.args[0], ['unused', 'runtime', 'ls'])
            result = json.loads(receipt.read_text())
            self.assertEqual(result['loaded_instances_after'], 1)
            self.assertEqual(result['cases'], [])

    def test_existing_receipt_prevents_all_live_actions(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = Path(tmp)/'key.private'; key.write_text('fixture-key')
            receipt = Path(tmp)/'receipt.json'; receipt.write_text('preserve')
            argv = ['native_regression.py', '--model', 'resource', '--lms', 'unused',
                    '--key-file', str(key), '--receipt', str(receipt), '--run']
            with patch('sys.argv', argv), patch('native_regression.urllib.request.urlopen',
                    side_effect=AssertionError('no HTTP on existing receipt')):
                with self.assertRaises(FileExistsError):
                    main()
            self.assertEqual(receipt.read_text(), 'preserve')


if __name__ == '__main__':
    unittest.main()
