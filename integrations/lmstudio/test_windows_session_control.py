import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from windows_session_control import require_target, signal_supervisor


class ConsoleTargetTests(unittest.TestCase):
    def test_only_separate_owned_member_group_is_accepted(self):
        require_target(10, 11, {10, 11, 12})
        for console, group, members in [(10, 0, {10}), (10, 10, {10}),
                                         (10, 11, {10}), (-1, 11, {-1, 11})]:
            with self.assertRaises((ValueError, RuntimeError)):
                require_target(console, group, members)

    def test_native_delivery_never_uses_broadcast_group(self):
        class Kernel:
            def FreeConsole(self): return True
            def AttachConsole(self, pid): return True
            def GetConsoleProcessList(self, ids, size):
                ids[0], ids[1], ids[2] = 10, 11, 12
                return 3
            def GenerateConsoleCtrlEvent(self, event, group):
                self.sent = (event, group)
                return True
        kernel = Kernel()
        with patch('windows_session_control.os.name', 'nt'), patch(
                'windows_session_control.ctypes.WinDLL', return_value=kernel, create=True):
            result = signal_supervisor(10, 11)
        self.assertEqual(kernel.sent, (1, 11))
        self.assertFalse(result['broadcast'])

    @unittest.skipUnless(os.name == 'nt', 'real disposable Windows console fixture')
    def test_real_targeted_signal_reaches_group_in_owned_console(self):
        # No LM Studio, gateway, model or weights. This fixture validates only the
        # OS control route; it is not product acceptance.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); marker = root/'ready.json'
            fixture = root/'holder.py'
            fixture.write_text('''import subprocess,sys,os,json,pathlib,signal,time
root=pathlib.Path(sys.argv[1])
code="""import signal,time,pathlib,sys
done=False
def stop(*args):
 global done
 done=True
signal.signal(signal.SIGBREAK,stop)
pathlib.Path(sys.argv[1]).write_text('ready')
while not done:time.sleep(.02)
"""
child=subprocess.Popen([sys.executable,'-c',code,str(root/'child-ready')],creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
(root/'ready.json').write_text(json.dumps({'holder':os.getpid(),'group':child.pid}))
raise SystemExit(child.wait())
''', encoding='utf-8')
            holder = subprocess.Popen([sys.executable, str(fixture), str(root)],
                                      creationflags=subprocess.CREATE_NEW_CONSOLE)
            try:
                deadline = time.monotonic()+10
                while (not marker.exists() or not (root/'child-ready').exists()) and time.monotonic() < deadline:
                    if holder.poll() is not None:
                        self.fail('console fixture exited before readiness')
                    time.sleep(.05)
                self.assertTrue((root/'child-ready').exists())
                ids = json.loads(marker.read_text())
                result = subprocess.run([sys.executable, 'windows_session_control.py', '--signal',
                    '--console-pid', str(ids['holder']), '--group-pid', str(ids['group'])],
                    capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertFalse(json.loads(result.stdout)['broadcast'])
                self.assertEqual(holder.wait(timeout=10), 0)
            finally:
                # No forced kill or broadcast on a failed route. If still alive,
                # retain its owned IDs for manual inspection rather than hide failure.
                if holder.poll() is None:
                    print('FIXTURE_CLEANUP_HOLD: inspect owned console PID', holder.pid)


if __name__ == '__main__':
    unittest.main()
