import unittest
from active_shutdown_acceptance import session_roles, shutdown_qualified


class ActiveShutdownTests(unittest.TestCase):
    def test_session_graph_requires_real_direct_gateway_and_watcher(self):
        table = {10: (1, 'a'), 11: (10, 'b'), 12: (11, 'c'), 13: (11, 'd')}
        self.assertEqual(session_roles(table, 10, 11, 12),
                         {'holder': 10, 'supervisor': 11, 'gateway': 12, 'watcher': 13})
        for changed in [None, {10: (1, 'a')}, dict(table, **{})]:
            if changed == table:
                changed = dict(table); changed[14] = (11, 'extra')
            with self.assertRaises(RuntimeError):
                session_roles(changed, 10, 11, 12)

    def test_live_decode_open_client_targeted_signal_and_cleanup_all_required(self):
        receipt = {'decode_phase_confirmed': True,
                   'signal': {'sent': True, 'broadcast': False}, 'session_exit': 0,
                   'client_kept_open_at_signal': True, 'server_closed_stream': True,
                   'reader_drained': True, 'stream_after': {'terminal': False},
                   'surviving_owned_identities': [],
                   'ports_free_after': {'gateway_port': True, 'engine_port': True}}
        self.assertTrue(shutdown_qualified(receipt))
        for key, value in [('decode_phase_confirmed', False), ('session_exit', 1),
                           ('signal', {'sent': True, 'broadcast': True}),
                           ('client_kept_open_at_signal', False),
                           ('server_closed_stream', False), ('reader_drained', False),
                           ('stream_after', {'terminal': True}),
                           ('surviving_owned_identities', [12]),
                           ('ports_free_after', {'gateway_port': False, 'engine_port': True})]:
            self.assertFalse(shutdown_qualified(dict(receipt, **{key: value})), key)


if __name__ == '__main__':
    unittest.main()
