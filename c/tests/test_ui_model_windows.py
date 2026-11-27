"""Fail-closed Windows gateway discovery and process identity checks."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location("ui_models_windows", Path(__file__).resolve().parents[2] / "ui/models.py")
models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(models)


class WindowsGateway(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        self.api.Error = RuntimeError
        self.api.NoSuchProcess = ProcessLookupError
        self.api.CONN_LISTEN = "LISTEN"
        self.process = self.api.Process.return_value
        self.process.pid = 123
        self.process.cmdline.return_value = ["python", "C:/coli", "serve", "--model", "model"]
        self.process.environ.return_value = {"COLI_API_KEY": "synthetic-fixture"}
        self.process.cwd.return_value = "C:/colibri"
        self.process.create_time.return_value = 42
        self.process.children.return_value = []
        self.api.net_connections.return_value = [SimpleNamespace(pid=123, status="LISTEN", laddr=SimpleNamespace(port=models.CFG.port))]
        for target, name, value in ((models.sys, "platform", "win32"), (models, "_psutil", self.api)):
            context = patch.object(target, name, value)
            context.start()
            self.addCleanup(context.stop)

    def test_discovery_preserves_auth_and_launch_environment(self):
        info = models.gateway_proc()
        self.assertTrue(info["coli"])
        self.assertEqual(info["key"], "synthetic-fixture")
        self.assertEqual(info["created"], 42)

    def test_ambiguous_listener_refused(self):
        self.api.net_connections.return_value.append(SimpleNamespace(pid=456, status="LISTEN", laddr=SimpleNamespace(port=models.CFG.port)))
        self.assertIsNone(models.gateway_proc())

    def test_reused_pid_never_terminated(self):
        info = models.gateway_proc()
        self.process.create_time.return_value = 99
        with self.assertRaises(RuntimeError):
            models.stop_gateway(info, {})
        self.process.terminate.assert_not_called()

    def test_foreign_process_never_terminated(self):
        self.process.cmdline.return_value = ["other-server"]
        info = models.gateway_proc()
        with self.assertRaises(RuntimeError):
            models.stop_gateway(info, {})
        self.process.terminate.assert_not_called()

    def test_owned_gateway_stopped(self):
        models.stop_gateway(models.gateway_proc(), {})
        self.process.terminate.assert_called_once()
        self.process.wait.assert_called_once_with(timeout=30)


if __name__ == "__main__":
    unittest.main()
