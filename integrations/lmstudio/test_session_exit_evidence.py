import json
from pathlib import Path
import unittest
from unittest.mock import patch
from launch_session import supervise
from launch_session import main


class SessionExitEvidenceTests(unittest.TestCase):
    def test_project_cli_is_forwarded_in_preview_without_starting(self):
        report = {'ready_to_attempt_build': True}
        with patch('launch_session.inspect', return_value=({}, {}, report, 'lms', 'node')) as inspect, patch(
                'launch_session.supervise') as start, patch('builtins.print'):
            self.assertEqual(main(['private-config.json', '--project', '.']), 0)
        self.assertEqual(inspect.call_args.kwargs['project'], Path('.').resolve())
        start.assert_not_called()

    def test_child_exit_codes_are_reported_without_commands_or_config(self):
        class Child:
            def __init__(self, pid, polled, code):
                self.pid, self.polled, self.code = pid, polled, code
            def poll(self): return self.polled
            def wait(self, timeout): return self.code
        gateway, watcher = Child(11, None, 0), Child(12, 0, 130)
        with patch('launch_session.port_available', return_value=True), patch(
                'launch_session.wait_ready', return_value=True), patch(
                'launch_session.spawn', side_effect=[gateway, watcher]), patch(
                'launch_session.stop_signal'), patch('builtins.print') as output:
            self.assertEqual(supervise(['private-gateway-command'], ['private-watcher-command'],
                {'gateway_port': 8001, 'engine_port': 8000}, ['a'], Path('.')), 1)
        rows = []
        for call in output.call_args_list:
            value = call.args[0]
            if value.startswith('{'):
                rows.append(json.loads(value))
        self.assertEqual(rows, [
            {'session_owned_child': 'gateway', 'pid': 11, 'exit_code': 0},
            {'session_owned_child': 'watcher', 'pid': 12, 'exit_code': 130}])
        self.assertNotIn('private-gateway-command', str(output.call_args_list))
        self.assertNotIn('private-watcher-command', str(output.call_args_list))


if __name__ == '__main__':
    unittest.main()
