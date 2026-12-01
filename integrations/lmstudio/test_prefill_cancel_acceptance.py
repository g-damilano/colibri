import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from prefill_cancel_acceptance import (StreamEvidence, controlled_prompt, main,
                                       prefill_window, qualified_prefill_stop, run)


def silent_stream():
    return {'http_status': 200, 'sse': True, 'role_events': 1,
            'output_fragments': 0, 'terminal': False, 'error': False}


class PrefillCancelTests(unittest.TestCase):
    def test_fragmented_headers_and_empty_role_are_not_output(self):
        evidence = StreamEvidence()
        raw = (b'HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n'
               b'data: {"choices":[{"delta":{"role":"assistant","content":""},'
               b'"finish_reason":null}]}\n\n')
        for byte in raw:
            evidence.feed(bytes([byte]))
        self.assertEqual(evidence.snapshot(), silent_stream())
        evidence.feed(b'data: {"choices":[{"delta":{}}]}\n\n')
        self.assertEqual(evidence.snapshot()['output_fragments'], 0)

    def test_text_reasoning_tools_terminal_errors_and_malformed_events_not_silent(self):
        for event in [
            {'choices': [{'delta': {'content': 'PRIVATE_FIXTURE'}}]},
            {'choices': [{'delta': {'reasoning_content': 'PRIVATE_FIXTURE'}}]},
            {'choices': [{'delta': {'tool_calls': [{'index': 0}]}}]},
            {'choices': [{'delta': {}, 'finish_reason': 'stop'}]},
            {'error': {'message': 'fixture'}},
        ]:
            evidence = StreamEvidence()
            evidence.feed(b'HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n')
            evidence.feed(b'data: '+json.dumps(event).encode()+b'\n\n')
            values = evidence.snapshot()
            self.assertTrue(values['output_fragments'] or values['terminal'] or values['error'])
            self.assertNotIn('PRIVATE_FIXTURE', str(values))
        evidence = StreamEvidence()
        evidence.feed(b'HTTP/1.0 200 OK\r\n\r\ndata: bad-json\n\n')
        self.assertTrue(evidence.snapshot()['error'])

    def test_native_reading_not_gateway_silence_alone_qualifies(self):
        controller = {'state': 'generating', 'active': 1}
        row = {'state': 'reading', 'prompt_tokens': 12000, 'tokens': 0, 'read_s': .1}
        native = {'http_status': 200, 'status': 'ok', 'live': [row]}
        self.assertTrue(prefill_window(controller, native, silent_stream()))
        for changed in [dict(native, live=[]), dict(native, live=[row, row]),
                        dict(native, http_status=503),
                        dict(native, live=[dict(row, state='writing')]),
                        dict(native, live=[dict(row, tokens=1)]),
                        dict(native, live=[dict(row, prompt_tokens=0)]),
                        dict(native, live=[dict(row, read_s=0)])]:
            self.assertFalse(prefill_window(controller, changed, silent_stream()))
        self.assertFalse(prefill_window({'state': 'loading', 'active': 0}, native, silent_stream()))
        self.assertFalse(prefill_window(controller, native, dict(silent_stream(), output_fragments=1)))

    def test_stop_before_disconnect_or_after_decode_cannot_pass(self):
        entry = {'cancel_event_observed': True, 'controller': {'state': 'unloading', 'active': 1},
                 'seconds_after_disconnect': .1, 'native_at_stop': {'live': []}}
        self.assertTrue(qualified_prefill_stop([entry], silent_stream()))
        for rows in [[], [dict(entry, cancel_event_observed=False)],
                     [dict(entry, seconds_after_disconnect=-.1)],
                     [dict(entry, native_at_stop={'live': [{'state': 'writing', 'tokens': 1}]})]]:
            self.assertFalse(qualified_prefill_stop(rows, silent_stream()))
        self.assertFalse(qualified_prefill_stop([entry], dict(silent_stream(), terminal=True)))

    def test_prompt_is_deterministic_bounded_and_nonprivate(self):
        prompt = controlled_prompt()
        self.assertEqual(prompt, controlled_prompt())
        self.assertEqual(prompt.count('Row '), 2048)
        self.assertLess(len(prompt.encode()), 200000)

    def test_occupied_port_does_not_create_engine(self):
        with patch('prefill_cancel_acceptance.validate_config'), patch(
                'prefill_cancel_acceptance.free_port', return_value=False), patch(
                'prefill_cancel_acceptance.ObservedEngine') as engine:
            with self.assertRaises(RuntimeError):
                run({'gateway_port': 8001, 'engine_port': 8000}, 'a', {})
            engine.assert_not_called()

    def test_preflight_never_runs_and_receipt_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); config = root/'config.private'; receipt = root/'receipt.json'
            config.write_text(json.dumps({'gateway_port': 8001, 'engine_port': 8000}))
            argv = ['prefill_cancel_acceptance.py', '--config', str(config),
                    '--model', 'a', '--receipt', str(receipt)]
            with patch('sys.argv', argv), patch('prefill_cancel_acceptance.validate_config'), patch(
                    'prefill_cancel_acceptance.free_port', return_value=True), patch(
                    'prefill_cancel_acceptance.run') as live, patch('builtins.print'):
                self.assertEqual(main(), 0)
                live.assert_not_called()
                before = receipt.read_bytes()
                with self.assertRaises(FileExistsError):
                    main()
                self.assertEqual(receipt.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
