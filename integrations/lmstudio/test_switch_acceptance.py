import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from switch_acceptance import distinct_inputs, switch_pass, exact_stream, run


class SwitchTests(unittest.TestCase):
    def test_distinct_input_gate_refuses_same_weights_even_with_different_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); weights = root/'weights.gguf'; weights.write_bytes(b'GGUFfixture')
            specs = {}
            for name in ('a', 'b'):
                directory = root/name; directory.mkdir()
                (directory/'config.json').write_text('{}')
                (directory/'gguf.json').write_text(json.dumps({'mode': 'link', 'gguf': str(weights)}))
                specs[name] = {'argv': ['python', '--model', str(directory), '--model-id', name]}
            cfg = {'models': specs}
            with patch('switch_acceptance.validate_config'):
                with self.assertRaises(ValueError):
                    distinct_inputs(cfg, 'a', 'b')
                other = root/'different.gguf'; other.write_bytes(b'GGUFdifferent')
                (root/'b/gguf.json').write_text(json.dumps({'mode': 'link', 'gguf': str(other)}))
                result = distinct_inputs(cfg, 'a', 'b')
                self.assertEqual([row['id'] for row in result], ['a', 'b'])
                self.assertIsNone(result[0]['weight_full_hash'])
                specs['b']['argv'][-1] = 'a'
                with self.assertRaises(ValueError):
                    distinct_inputs(cfg, 'a', 'b')

    def test_missing_or_false_reclamation_and_selection_cannot_pass(self):
        receipt = {'unknown_id_refused_without_start': True,
                   'completed_phases': [{'model': name, 'native_ids': [name],
                       'output': {'exact_event_model': True, 'output_chunks': 1, 'done': True}}
                       for name in ('a', 'b', 'a')],
                   'engine_starts': [{'model': name} for name in ('a', 'b', 'a')],
                   'reclaimed_stops': [{'survivors': []} for _ in range(3)],
                   'cleanup_confirmed': True, 'surviving_owned_identities': [],
                   'requests_drained': True,
                   'ports_free_after': {'gateway_port': True, 'engine_port': True}}
        self.assertTrue(switch_pass(receipt, 'a', 'b'))
        for key, value in [('unknown_id_refused_without_start', False),
                           ('engine_starts', [{'model': 'a'}]),
                           ('cleanup_confirmed', False), ('surviving_owned_identities', None),
                           ('reclaimed_stops', [{'survivors': [10]}]*3)]:
            self.assertFalse(switch_pass(dict(receipt, **{key: value}), 'a', 'b'))
        wrong = copy.deepcopy(receipt)
        wrong['completed_phases'][1]['native_ids'] = ['a']
        self.assertFalse(switch_pass(wrong, 'a', 'b'))

    def test_exact_sse_requires_correct_model_output_and_completion(self):
        class Response:
            status = 200
            def getheader(self, *args): return 'text/event-stream'
            def __iter__(self): return iter(self.rows)
        class Connection:
            def request(self, *args): pass
            def getresponse(self): return response
            def close(self): pass
        response = Response()
        def rows(model='a', output=True, terminal=True):
            values = [{'model': model, 'choices': [{'delta': {'content': 'public-fixture' if output else ''},
                                                   'finish_reason': None}]}]
            if terminal:
                values.append({'model': model, 'choices': [{'delta': {}, 'finish_reason': 'stop'}]})
            result = [b'data: '+json.dumps(v).encode()+b'\n' for v in values]
            return result+([b'data: [DONE]\n'] if terminal else [])
        with patch('switch_acceptance.http.client.HTTPConnection', return_value=Connection()):
            response.rows = rows()
            self.assertTrue(exact_stream(1, 'a', 1)['exact_event_model'])
            for bad in [rows(model='b'), rows(output=False), rows(terminal=False)]:
                response.rows = bad
                diagnostic = {}
                with self.assertRaises(RuntimeError):
                    exact_stream(1, 'a', 1, diagnostic)
                self.assertGreater(diagnostic['sse_events'], 0)
                self.assertNotIn('public-fixture', str(diagnostic))

    def test_occupied_port_does_not_create_engine(self):
        with patch('switch_acceptance.distinct_inputs', return_value=[]), patch(
                'switch_acceptance.free_port', return_value=False), patch(
                'switch_acceptance.ObservedEngine.__init__') as start:
            with self.assertRaises(RuntimeError):
                run({'gateway_port': 1, 'engine_port': 2}, 'a', 'b', {})
        start.assert_not_called()


if __name__ == '__main__':
    unittest.main()
