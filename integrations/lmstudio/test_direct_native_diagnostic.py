import unittest
from unittest.mock import patch
from direct_native_diagnostic import compare, empty_terminal, run


class DirectDiagnosticTests(unittest.TestCase):
    def test_complete_empty_evidence_required_not_just_zero_count(self):
        value = {'http_status': 200, 'done': True, 'finish': True, 'output_chunks': 0,
                 'sse_events': 2, 'model_mismatch': False, 'error_event': False}
        self.assertTrue(empty_terminal(value))
        self.assertEqual(compare(value, value), 'EMPTY_COMPLETION_REPRODUCED_WITHOUT_GATEWAY')
        for key, changed in [('http_status', 500), ('done', False), ('finish', False),
                             ('output_chunks', 1), ('model_mismatch', True),
                             ('error_event', True), ('sse_events', 0)]:
            self.assertFalse(empty_terminal(dict(value, **{key: changed})))
        self.assertEqual(compare(dict(value, output_chunks=1), value),
                         'DIRECT_OUTPUT_DIFFERS_FROM_RETAINED_GATEWAY_CASE')
        self.assertTrue(compare({}, value).startswith('HOLD'))

    def test_occupied_ports_cannot_create_engine(self):
        with patch('direct_native_diagnostic.distinct_inputs', return_value=[]), patch(
                'direct_native_diagnostic.free_port', return_value=False), patch(
                'direct_native_diagnostic.ObservedEngine') as engine:
            with self.assertRaises(RuntimeError):
                run({'gateway_port': 1, 'engine_port': 2}, 'a', 'b', {}, {})
        engine.assert_not_called()

    def test_reference_must_be_actual_empty_second_model(self):
        with patch('direct_native_diagnostic.distinct_inputs', return_value=[]), patch(
                'direct_native_diagnostic.free_port', return_value=True), patch(
                'direct_native_diagnostic.ObservedEngine') as engine:
            with self.assertRaises(ValueError):
                run({'gateway_port': 1, 'engine_port': 2}, 'a', 'b',
                    {'phase_attempts': [{'model': 'a', 'stream_diagnostic': {}}]}, {})
        engine.assert_not_called()


if __name__ == '__main__':
    unittest.main()
