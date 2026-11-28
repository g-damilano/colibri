import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from tools import dory_nr4_g1_admission as admission
from tools import dory_nr4_g1_runner as runner
from tools import dory_nr4_g1_process as process
from tools.dory_boundary_monitor import MonitorState, WorkerRegistry
from test_dory_boundary_monitor import Clock, grant, observation
import test_dory_nr4_g1_process as process_tests


class SimulatedMonitor:
    """Existing real monitor state machine driven ONLY by CPU fixture evidence."""
    def __init__(self):
        self.clock = Clock()
        self.registry = WorkerRegistry(clock=self.clock)
        self.state = MonitorState(grant(), clock=self.clock, registry=self.registry)
        self.sequence = 0
        self.bad = False
        self.fail_fence = False
        self.on_register = self.on_sample = None
        self.cutoff = None
        self.sample()

    def sample(self):
        if self.on_sample:
            self.on_sample()
        self.clock.now += .01
        self.sequence += 1
        raw = observation(self.clock, self.sequence)
        if self.bad:
            raw["coverage"]["complete"] = False
        self.state.observe(raw)
        return self.state.sample()

    def register_worker(self, identity):
        self.registry.register(identity)
        if self.on_register:
            self.on_register()

    def release_worker(self, identity, verified):
        if verified is True:
            self.registry.release(identity)
        else:
            self.state.violation("private_cleanup_unverified")

    def finalize_coverage(self, cutoff, deadline):
        if self.registry.roots:
            raise ValueError("fence before root cleanup")
        if self.fail_fence:
            raise ValueError("simulated interval watermark missing")
        self.cutoff = cutoff
        self.sample()
        if self.state.coverage["end"] < cutoff or self.clock() >= deadline:
            raise ValueError("simulated final interval not covered")


@unittest.skipUnless(sys.platform == "win32", "real Job-contained CPU integration")
class AdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        process_tests.ProcessTests.setUpClass()

    @classmethod
    def tearDownClass(cls):
        process_tests.ProcessTests.tearDownClass()

    def setUp(self):
        self.worker = process_tests.ProcessTests()
        self.worker.setUp()
        self.addCleanup(self.worker.doCleanups)
        self.monitor = SimulatedMonitor()
        self.session = admission.CpuAdmissionSession(
            self.monitor, self.worker.identity, clock=self.monitor.clock)
        self.adapter = process.ProcessAdapter(self.worker.root / "admitted",
                                              cpu_test=True, checkpoint=self.session, timeout=3)

    def run_worker(self, mode="reference"):
        return self.adapter(self.worker.corpus, self.worker.case, mode, self.worker.identity)

    def test_real_pair_registration_cleanup_and_final_fence(self):
        a, b = self.run_worker(), self.run_worker("candidate")
        runner.compare_buffers(a["output"], b["output"], self.worker.case["output_bytes"])
        self.assertEqual(self.monitor.registry.registrations, 2)
        self.assertFalse(self.monitor.registry.roots)
        self.assertEqual(len(self.monitor.registry.retired), 2)
        result = self.session.finalize()
        self.assertTrue(result["passed"])
        self.assertEqual(result["scope"], "CPU simulated admission protocol only")
        self.assertEqual(result["gpu_runs"], 0)
        self.assertEqual(result["cleanup_cutoff"], self.monitor.cutoff)
        with self.assertRaises(runner.GateError):
            self.session.checkpoint()

    def test_revocation_before_start_gate_cleans_root_without_target(self):
        self.monitor.on_register = lambda: setattr(self.monitor, "bad", True)
        with self.assertRaises(ValueError):
            self.run_worker()
        self.assertFalse((self.worker.root / "admitted/1/output.f32").exists())
        self.assertFalse(self.monitor.registry.roots)
        self.assertIsNotNone(self.session.failed)
        self.monitor.bad = False
        with self.assertRaises(runner.GateError):
            self.session.finalize()

    def test_revocation_during_process_cleans_tree_and_latches(self):
        import json
        import psutil
        self.worker.configure("timeout_tree")
        # Rebind before any generation starts, never mutate an active seal.
        self.session = admission.CpuAdmissionSession(
            self.monitor, self.worker.identity, clock=self.monitor.clock)
        self.adapter.checkpoint = self.session
        pids = self.worker.root / "admitted/1/pids.json"
        self.monitor.on_sample = lambda: setattr(self.monitor, "bad", pids.exists())
        with self.assertRaises(ValueError):
            self.run_worker()
        self.assertTrue(pids.exists())
        self.assertTrue(all(not psutil.pid_exists(pid) for pid in json.loads(pids.read_text())))
        self.assertFalse(self.monitor.registry.roots)
        with self.assertRaises(runner.GateError):
            self.session.checkpoint()

    def test_request_seal_change_denied_before_spawn(self):
        changed = copy.deepcopy(self.worker.identity)
        changed["device"] = 9
        with patch.object(process.subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(runner.GateError, "identity changed"):
                self.adapter(self.worker.corpus, self.worker.case, "reference", changed)
            spawn.assert_not_called()

    def test_cleanup_failure_cannot_retire_or_finalize(self):
        self.session.checkpoint()
        root = dict(pid=123, created=12., executable="CPU simulated worker")
        self.session.reserve_worker()
        self.session.register_worker(root)
        with self.assertRaisesRegex(runner.GateError, "cleanup unverified"):
            self.session.release_worker(root, False)
        self.assertTrue(self.monitor.registry.roots)
        with self.assertRaises(runner.GateError):
            self.session.finalize()

    def test_start_cap_and_no_automatic_new_generation(self):
        for i in range(8):
            root = dict(pid=100 + i, created=12., executable="CPU simulated worker")
            self.session.reserve_worker()
            self.session.register_worker(root)
            self.session.release_worker(root, True)
        with patch.object(process.subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(runner.GateError, "start cap"):
                self.run_worker()
            spawn.assert_not_called()
        self.assertEqual(self.monitor.registry.registrations, 8)
        with self.assertRaises(runner.GateError):
            self.session.checkpoint()

    def test_process_cleanup_exception_still_notifies_unverified_release(self):
        actual = process.subprocess.Popen
        def spawn(*args, **kwargs):
            child = actual(*args, **kwargs)
            wait = child.wait
            def broken_wait(timeout=None):
                if timeout == 10:
                    raise RuntimeError("injected final process wait failure")
                return wait(timeout=timeout)
            child.wait = broken_wait
            return child
        with patch.object(process.subprocess, "Popen", side_effect=spawn):
            with self.assertRaisesRegex(runner.GateError, "cleanup unverified"):
                self.run_worker()
        self.assertTrue(self.monitor.registry.roots)
        self.assertIsNotNone(self.session.failed)
        self.assertIn("private_cleanup_unverified", self.monitor.state.failures)

    def test_final_coverage_failure_and_expiry_latch(self):
        self.session.checkpoint()
        self.monitor.fail_fence = True
        with self.assertRaisesRegex(ValueError, "watermark"):
            self.session.finalize()
        self.monitor.fail_fence = False
        with self.assertRaises(runner.GateError):
            self.session.finalize()
        other = admission.CpuAdmissionSession(self.monitor, self.worker.identity,
                                              clock=self.monitor.clock, lifetime=.01)
        self.monitor.clock.now += 1
        with self.assertRaisesRegex(runner.GateError, "deadline"):
            other.checkpoint()

    def test_cuda_identity_never_constructs_live_session(self):
        native = dict(self.worker.identity, kind="cuda_fixture_worker")
        with self.assertRaisesRegex(runner.GateError, "GPU HOLD"):
            admission.CpuAdmissionSession(self.monitor, native)


class PlanTests(unittest.TestCase):
    def test_native_plan_is_read_only_and_exposes_generation_cost(self):
        case = dict(id="case", format=114, width=512, outputs=9, rows=8, row_words=105,
                    shared_cap=101376, expected_dispatch={}, files={
                        "weights.u32le": dict(path="w"), "activations.f32le": dict(path="x")})
        identity = dict(kind="cuda_fixture_worker", device=0,
                        reference=dict(path="reference with spaces.exe", sha256="a"),
                        candidate=dict(path="candidate.exe", sha256="b"))
        with (patch.object(runner, "check_identity"),
              patch.object(runner, "verified_corpus", return_value=dict(cases=[case] * 128)),
              patch.object(process.subprocess, "Popen") as spawn):
            plan = admission.native_plan(Path("corpus"), identity, Path("destination"))
        spawn.assert_not_called()
        self.assertEqual(plan["starts"], 256)
        self.assertEqual(plan["minimum_generations"], 32)
        self.assertFalse(plan["automatic_restart_or_rebaseline"])
        self.assertEqual(plan["gpu_execution"], "HOLD")
        self.assertEqual(plan["calls"][0]["argv"][1:9],
                         ["--case", "114", "512", "9", "8", "105", "101376", "0"])

    def test_screen_fits_one_generation_without_claiming_complete_G1(self):
        from tools import dory_nr4_g1_fixtures as f
        cases = [dict(c, id=str(i), row_words=1, files={
            "weights.u32le": dict(path="w"), "activations.f32le": dict(path="x")},
            expected_dispatch=f.dispatch(c["width"], c["rows"], c["shared_cap"]))
                 for i, c in enumerate(f.cases())]
        identity = dict(kind="cuda_fixture_worker", device=0,
                        reference=dict(path="reference.exe", sha256="a"),
                        candidate=dict(path="candidate.exe", sha256="b"))
        with (patch.object(runner, "check_identity"),
              patch.object(runner, "verified_corpus", return_value=dict(cases=cases))):
            plan = admission.native_plan(Path("corpus"), identity, Path("screen"), screen=True)
        self.assertEqual(plan["starts"], 8)
        self.assertEqual(plan["minimum_generations"], 1)
        self.assertEqual(plan["stage"], "falsification_screen_not_complete_G1")
        self.assertEqual({r["expected_dispatch"]["runtime_nr"] for r in plan["calls"]}, {2, 3, 4})
