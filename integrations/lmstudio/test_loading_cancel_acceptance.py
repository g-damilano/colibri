import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from loading_cancel_acceptance import (has_owned_gpu_allocation, loading_window,
                                       main, qualified_stop, run)


class LoadingCancelTests(unittest.TestCase):
    def test_loading_phase_is_not_inferred_from_a_later_abort(self):
        self.assertTrue(loading_window({'state': 'loading'}, False, False))
        for state, ready, data in [('idle', False, False), ('generating', False, False),
                                   ('loading', True, False), ('loading', False, True)]:
            self.assertFalse(loading_window({'state': state}, ready, data))

    def test_gpu_observation_requires_owned_identity_and_positive_counter(self):
        good = {'owned_identity_present': True, 'dedicated_counter_bytes': 4096}
        self.assertTrue(has_owned_gpu_allocation({'processes': [good]}))
        for row in [dict(good, owned_identity_present=False),
                    dict(good, dedicated_counter_bytes=None),
                    dict(good, dedicated_counter_bytes=0)]:
            self.assertFalse(has_owned_gpu_allocation({'processes': [row]}))

    def test_spontaneous_failed_start_cannot_pass_as_cancellation(self):
        good = {'controller_state': 'loading', 'ready_seen': False,
                'cancel_event_observed': True, 'seconds_after_disconnect': .1}
        self.assertTrue(qualified_stop([good]))
        for entries in [[], [{}], [dict(good, cancel_event_observed=False)],
                        [dict(good, seconds_after_disconnect=-.1)],
                        [dict(good, seconds_after_disconnect=None)],
                        [dict(good, ready_seen=True)],
                        [dict(good, controller_state='generating')]]:
            self.assertFalse(qualified_stop(entries))

    def test_occupied_port_never_constructs_an_engine(self):
        with patch('loading_cancel_acceptance.validate_config'), patch(
                'loading_cancel_acceptance.free_port', return_value=False), patch(
                'loading_cancel_acceptance.ObservedEngine') as engine:
            with self.assertRaises(RuntimeError):
                run({'gateway_port': 8001, 'engine_port': 8000}, 'a', {})
            engine.assert_not_called()

    def test_read_only_preflight_and_receipt_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); config = root/'config.private'; receipt = root/'receipt.json'
            config.write_text(json.dumps({'gateway_port': 8001, 'engine_port': 8000}))
            argv = ['loading_cancel_acceptance.py', '--config', str(config),
                    '--model', 'a', '--receipt', str(receipt)]
            with patch('sys.argv', argv), patch('loading_cancel_acceptance.validate_config'), patch(
                    'loading_cancel_acceptance.free_port', return_value=True), patch(
                    'loading_cancel_acceptance.run') as live, patch('builtins.print'):
                self.assertEqual(main(), 0)
                live.assert_not_called()
                before = receipt.read_bytes()
                with self.assertRaises(FileExistsError):
                    main()
                self.assertEqual(receipt.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
