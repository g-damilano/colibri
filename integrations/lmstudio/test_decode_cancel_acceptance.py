import unittest
from prefill_cancel_acceptance import decode_prompt, decode_window, qualified_decode_stop, run


class DecodeCancelTests(unittest.TestCase):
    def setUp(self):
        self.controller = {'state': 'generating', 'active': 1}
        self.row = {'state': 'writing', 'prompt_tokens': 48, 'tokens': 4}
        self.native = {'http_status': 200, 'status': 'ok', 'live': [self.row]}
        self.stream = {'http_status': 200, 'sse': True, 'output_fragments': 2,
                       'terminal': False, 'error': False}

    def test_native_writing_and_received_output_both_required(self):
        self.assertTrue(decode_window(self.controller, self.native, self.stream))
        for native in [dict(self.native, live=[]), dict(self.native, live=[self.row, self.row]),
                       dict(self.native, live=[dict(self.row, state='reading')]),
                       dict(self.native, live=[dict(self.row, tokens=0)]),
                       dict(self.native, live=[dict(self.row, tokens=3)]),
                       dict(self.native, http_status=503)]:
            self.assertFalse(decode_window(self.controller, native, self.stream))
        self.assertFalse(decode_window(self.controller, self.native,
                                       dict(self.stream, output_fragments=0)))
        self.assertFalse(decode_window({'state': 'loading', 'active': 0},
                                       self.native, self.stream))

    def test_completed_or_error_stream_is_not_a_decode_abort(self):
        for stream in [dict(self.stream, terminal=True), dict(self.stream, error=True),
                       dict(self.stream, sse=False)]:
            self.assertFalse(decode_window(self.controller, self.native, stream))

    def test_cleanup_requires_cancellation_and_exclusive_lease(self):
        entry = {'cancel_event_observed': True, 'controller': {'state': 'unloading', 'active': 1},
                 'seconds_after_disconnect': .1, 'native_at_stop': self.native}
        self.assertTrue(qualified_decode_stop([entry], self.stream))
        self.assertTrue(qualified_decode_stop(
            [dict(entry, native_at_stop={'live': []})], self.stream))
        for changed in [dict(entry, cancel_event_observed=False),
                        dict(entry, seconds_after_disconnect=-.1),
                        dict(entry, controller={'state': 'unloading', 'active': 0}),
                        dict(entry, native_at_stop={'live': [dict(self.row, state='reading')]})]:
            self.assertFalse(qualified_decode_stop([changed], self.stream))
        self.assertFalse(qualified_decode_stop([entry], dict(self.stream, terminal=True)))

    def test_public_prompt_is_short_and_deterministic(self):
        self.assertEqual(decode_prompt(), decode_prompt())
        self.assertLess(len(decode_prompt().encode()), 1000)

    def test_unknown_phase_refused_before_any_config_or_engine_work(self):
        with self.assertRaises(ValueError):
            run({}, 'a', {}, 'unknown')


if __name__ == '__main__':
    unittest.main()
