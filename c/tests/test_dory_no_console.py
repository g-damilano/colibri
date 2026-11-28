from unittest.mock import patch
import unittest

import openai_server as gateway
from family_registry import family_by_id
from test_openai_server import FakeProcess


class DoryNoConsoleTests(unittest.TestCase):
    def flags(self, family, platform):
        process = FakeProcess(lambda *_: None)
        with patch.object(gateway.subprocess, "Popen", return_value=process) as spawn, (
                patch.object(gateway.sys, "platform", platform)), (
                patch.object(gateway.subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, create=True)), (
                patch.object(gateway.subprocess, "CREATE_NO_WINDOW", 0x08000000, create=True)), (
                patch.object(gateway, "_win_kill_on_close_job", return_value=None)):
            engine = gateway.Engine("fixture", "missing-fixture-model", env={"CTX": "2048"},
                                    family=family_by_id(family))
        try:
            args = spawn.call_args.kwargs
            self.assertEqual(args["stdin"], gateway.subprocess.PIPE)
            self.assertEqual(args["stdout"], gateway.subprocess.PIPE)
            self.assertEqual(args["bufsize"], 0)
            return args["creationflags"]
        finally:
            engine.close()

    def test_dory_windows_is_hidden_and_group_is_preserved(self):
        self.assertEqual(self.flags("dory", "win32"), 0x08000200)

    def test_other_windows_families_keep_existing_flags(self):
        self.assertEqual(self.flags("qwen36", "win32"), 0x200)

    def test_non_windows_dory_unchanged(self):
        self.assertEqual(self.flags("dory", "linux"), 0)
