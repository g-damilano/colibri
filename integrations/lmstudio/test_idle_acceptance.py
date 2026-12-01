import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from idle_acceptance import expiry_boundary_observed, main, run
from windows_memory import owned_memory, qualify


class IdleAcceptanceTests(unittest.TestCase):
    def test_boundary_requires_real_threshold_and_expiry_origin(self):
        entry = {'requested_by_expiry': True, 'idle_seconds_at_stop_entry': 180.1}
        self.assertTrue(expiry_boundary_observed([entry]))
        for entries in (None, [], [{}], [dict(entry, idle_seconds_at_stop_entry=179.999)],
                        [dict(entry, requested_by_expiry=False)]):
            self.assertFalse(expiry_boundary_observed(entries))

    def test_short_ttl_cannot_stand_in_for_180_seconds(self):
        with patch('idle_acceptance.ObservedEngine', side_effect=AssertionError(
                'must refuse before creating an engine')):
            with self.assertRaises(ValueError):
                run({'idle_ttl': 15}, 'a', {})

    def test_preflight_never_launches_and_existing_receipt_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); config = root/'config.private'
            config.write_text(json.dumps({'idle_ttl': 180}))
            receipt = root/'receipt.json'
            argv = ['idle_acceptance.py', '--config', str(config),
                    '--model', 'a', '--receipt', str(receipt)]
            with patch('sys.argv', argv), patch('idle_acceptance.validate_config'), patch(
                    'idle_acceptance.free_port', return_value=True), patch(
                    'idle_acceptance.run', side_effect=AssertionError('no live run')), patch(
                    'builtins.print'):
                # Required ports are still validated; no silent default.
                config.write_text(json.dumps({'idle_ttl': 180, 'gateway_port': 8001,
                                               'engine_port': 8000}))
                self.assertEqual(main(), 0)
                before = receipt.read_bytes()
                with self.assertRaises(FileExistsError):
                    main()
                self.assertEqual(receipt.read_bytes(), before)


class WindowsMemoryTests(unittest.TestCase):
    def test_memory_attribution_requires_creation_identity(self):
        raw = {'gpu_counter_available': True,
               'processes': [{'pid': 11, 'created': 'owned', 'working_set_bytes': 1024},
                             {'pid': 12, 'created': 'reused', 'working_set_bytes': 9999}],
               'gpu': [{'pid': 11, 'bytes': 2048, 'samples': 1},
                       {'pid': 12, 'bytes': 9999, 'samples': 1}]}
        rows = qualify(raw, {11: 'owned', 12: 'old', 13: 'gone'})['processes']
        self.assertEqual(rows[0]['dedicated_counter_bytes'], 2048)
        self.assertEqual(rows[0]['working_set_bytes'], 1024)
        self.assertFalse(rows[1]['owned_identity_present'])
        self.assertIsNone(rows[1]['dedicated_counter_bytes'])
        self.assertIsNone(rows[1]['working_set_bytes'])
        self.assertFalse(rows[2]['pid_present'])
        self.assertIsNone(rows[2]['dedicated_counter_bytes'])

    def test_missing_counter_not_reported_as_zero(self):
        raw = {'processes': [{'pid': 11, 'created': 'owned', 'working_set_bytes': 1024}],
               'gpu': [], 'gpu_counter_available': False}
        result = qualify(raw, {11: 'owned'})
        self.assertFalse(result['gpu_counter_available'])
        self.assertIsNone(result['processes'][0]['dedicated_counter_bytes'])

    def test_only_positive_integer_process_ids_reach_powershell(self):
        with patch('windows_memory.os.name', 'nt'), patch(
                'windows_memory.subprocess.run', side_effect=AssertionError('no subprocess')):
            for owned in ({}, {'11;evil': 'x'}, {-1: 'x'}, {True: 'x'}):
                with self.assertRaises(ValueError):
                    owned_memory(owned)


if __name__ == '__main__':
    unittest.main()
