import copy
from dataclasses import asdict
from pathlib import Path
import subprocess
import threading
import time
import unittest
from unittest.mock import Mock, patch

from tools.dory_boundary_controller import PreserveRuntimeLease, require_idle
from tools.dory_boundary_monitor import (
    BoundedMonitor, ExclusiveGrant, MonitorState, ProcessIdentity, ReadOnlyProbe, WorkerRegistry,
)


class Clock:
    now = 0.
    def __call__(self):
        return self.now


OWNER = ProcessIdentity(10, 100., "C:/controller/python.exe")
WORKER = ProcessIdentity(20, 200., "C:/worker/python.exe")


def grant():
    return ExclusiveGrant("CPU fixture coordination only", OWNER, ("GPU-fixture",), 0., 360., True)


def observation(clock, sequence=1):
    return dict(
        started_monotonic=clock(), finished_monotonic=clock(), query_ok=True,
        ownership_verified=True, installed_idle=True, active=0, queued=0,
        runtime_state={"running": True, "model": "incumbent", "tier": "cpu",
                       "owner": dict(pid=1, created=2., executable="python.exe"),
                       "context": 2048, "max_tokens": 32, "slots": 1,
                       "models": {"data": [{"id": "fixture"}]}},
        activity_epoch=dict(admitted=0, completed=0, failed=0, rejected=0, timed_out=0,
                            cancelled=0, engine_restarts=0,
                            owner=dict(pid=1, created=2., executable="python.exe")),
        devices=["GPU-fixture"], gpu_processes=[], events=[], controller_identity=asdict(OWNER),
        coverage=dict(complete=True, provider="CPU simulated durable feed", generation="fixture-1",
                      sequence=sequence, begin=0., end=clock(), dropped=0),
    )


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.registry = WorkerRegistry(clock=self.clock)
        self.state = MonitorState(grant(), clock=self.clock, registry=self.registry)

    def prime(self):
        self.state.observe(observation(self.clock, 1))
        self.clock.now = .1
        self.state.observe(observation(self.clock, 2))
        require_idle(self.state.sample(), now=self.clock())

    def test_positive_detached_samples_and_controller_adapter(self):
        self.assertFalse(self.state.sample()["ownership_verified"])
        self.prime()
        returned = self.state.sample()
        returned["activity_epoch"]["admitted"] = 999
        self.assertEqual(self.state.sample()["activity_epoch"]["admitted"], 0)
        lease = PreserveRuntimeLease(self.state.sample, self.clock)
        lease.acquire()
        lease.restore()
        lease.verify_restored()

    def test_transient_contention_latches_after_clean_observation(self):
        self.prime()
        self.clock.now = .2
        bad = observation(self.clock, 3)
        bad["gpu_processes"] = [dict(identity=asdict(WORKER), worker_root=None)]
        self.state.observe(bad)
        self.clock.now = .3
        self.state.observe(observation(self.clock, 4))
        row = self.state.sample()
        self.assertGreater(row["violations"], 0)
        with self.assertRaises(ValueError):
            require_idle(row, now=self.clock())
        self.assertIn("foreign_gpu_attachment", self.state.summary()["violations"])

    def test_old_positive_cache_cannot_bypass_latch_while_publication_is_locked(self):
        self.prime()
        self.assertTrue(self.state.published["ownership_verified"])
        self.state.violation("foreign_gpu_attachment")
        held, release = threading.Event(), threading.Event()
        def hold():
            with self.state.lock:
                held.set()
                release.wait(1)
        thread = threading.Thread(target=hold)
        thread.start()
        try:
            self.assertTrue(held.wait(1))
            row = self.state.sample()
            self.assertFalse(row["ownership_verified"])
            with self.assertRaises(ValueError):
                require_idle(row, now=self.clock())
        finally:
            release.set()
            thread.join(timeout=1)

    def test_stale_gap_cannot_be_repaired_by_fresh_observation(self):
        self.prime()
        self.clock.now = 1.2
        self.state.observe(observation(self.clock, 3))
        self.assertIn("coverage_gap", self.state.summary()["violations"])
        self.assertFalse(self.state.sample()["activity_covered"])
        another = MonitorState(grant(), clock=self.clock)
        self.clock.now = 2.2
        self.assertFalse(another.sample()["ownership_verified"])
        self.assertIn("startup_coverage_gap", another.summary()["violations"])

    def test_runtime_epochs_device_identity_and_coverage_faults(self):
        changes = {
            "completed_between_polls": lambda r: r["activity_epoch"].update(admitted=1, completed=1),
            "incarnation": lambda r: r["activity_epoch"].update(engine_restarts=2),
            "new_model": lambda r: r["runtime_state"].update(model="user-choice"),
            "unknown_state": lambda r: r.update(runtime_state=None),
            "devices": lambda r: r.update(devices=["GPU-other"]),
            "controller_reuse": lambda r: r["controller_identity"].update(created=101.),
            "query_failed": lambda r: r.update(query_ok=False),
            "unknown_WDDM": lambda r: r["coverage"].update(complete=False),
            "event_gap": lambda r: r["coverage"].update(dropped=1),
            "provider_reset": lambda r: r["coverage"].update(generation="new"),
            "sequence_gap": lambda r: r["coverage"].update(sequence=8),
            "interval_gap": lambda r: r["coverage"].update(begin=.15),
            "transient_event": lambda r: r.update(events=[{"kind": "foreign_compute"}]),
        }
        for name, change in changes.items():
            with self.subTest(name=name):
                self.setUp()
                self.prime()
                self.clock.now = .2
                bad = observation(self.clock, 3)
                change(bad)
                self.state.observe(bad)
                self.clock.now = .3
                self.state.observe(observation(self.clock, 4))
                self.assertFalse(self.state.sample()["ownership_verified"])

    def test_grant_missing_expired_and_polling_only_never_admit(self):
        for authority in (None, ExclusiveGrant("", OWNER, ("GPU-fixture",), 0., 360., True),
                          ExclusiveGrant("fixture", OWNER, ("GPU-fixture",), 0., 360., False)):
            with self.subTest(authority=authority):
                state = MonitorState(authority, clock=self.clock)
                state.observe(observation(self.clock))
                self.assertFalse(state.sample()["exclusive_gpu"])
        self.prime()
        self.clock.now = 360.
        self.assertFalse(self.state.sample()["exclusive_gpu"])
        state = MonitorState(grant(), clock=Clock())
        row = observation(Clock())
        row["coverage"] = {"complete": False, "reason": "snapshot only"}
        state.observe(row)
        self.assertIn("interval_coverage_unknown", state.summary()["violations"])

    def test_registered_roots_pid_reuse_and_retirement(self):
        self.registry.register(asdict(WORKER))
        self.prime()
        row = observation(self.clock, 3)
        row["gpu_processes"] = [dict(identity=dict(pid=21, created=201., executable="engine.exe"),
                                    worker_root=asdict(WORKER))]
        self.state.observe(row)
        self.assertTrue(self.state.sample()["exclusive_gpu"])
        self.registry.release(asdict(WORKER))
        # Retain proven retired identity for a snapshot that was in flight at teardown.
        self.assertTrue(self.registry.contains(asdict(WORKER)))
        self.assertTrue(self.registry.authorizes(asdict(WORKER), .05))
        self.assertFalse(self.registry.authorizes(asdict(WORKER), .2))
        self.assertFalse(self.registry.contains(dict(asdict(WORKER), created=202.)))
        with self.assertRaises(ValueError):
            self.registry.release(asdict(WORKER))
        for index in range(7):
            root = dict(pid=30 + index, created=300. + index, executable="python.exe")
            self.registry.register(root)
            self.registry.release(root)
        with self.assertRaises(ValueError):
            self.registry.register(dict(pid=99, created=999., executable="python.exe"))

    def test_late_cleanup_events_expiry_and_malformed_inputs(self):
        self.prime()
        self.state.violation("cleanup_foreign_event")
        self.state.observe(observation(self.clock, 3))
        self.assertFalse(self.state.sample()["activity_covered"])
        for mutate in (lambda r: r.update(finished_monotonic=100.),
                       lambda r: r.update(started_monotonic=float("nan")),
                       lambda r: r.update(gpu_processes=[{}] * 257),
                       lambda r: r["runtime_state"].update(models={"data": "unknown"}),
                       lambda r: r["runtime_state"].update(models={"data": [None]}),
                       lambda r: r["runtime_state"].update(extra="x" * 70000),
                       lambda r: r.update(runtime_state={"running": False},
                                          activity_epoch={"running": False})):
            with self.subTest(mutate=mutate):
                state = MonitorState(grant(), clock=Clock())
                row = observation(Clock())
                mutate(row)
                state.observe(row)
                self.assertFalse(state.sample()["ownership_verified"])
        for i in range(100):
            self.state.violation("bounded_reason_" + str(i))
        self.assertLessEqual(len(self.state.summary()["violations"]), 33)

    def make_background(self, **bounds):
        class Source:
            sequence = 0
            hold, die = False, False
            entered, release = threading.Event(), threading.Event()
            def read(self, timeout):
                if self.hold:
                    self.entered.set()
                    self.release.wait(1)
                if self.die:
                    raise SystemExit("CPU provider exit")
                self.sequence += 1
                return observation(time.monotonic, self.sequence)
        now = time.monotonic()
        authority = ExclusiveGrant("CPU interval fixture", OWNER, ("GPU-fixture",),
                                   now, now + 359., True)
        source = Source()
        monitor = BoundedMonitor(source, authority, interval=.01, **bounds).start()
        self.assertTrue(monitor.ready_event.wait(1))
        return source, monitor

    def test_final_fence_covers_cleanup_and_times_out_without_new_evidence(self):
        source, monitor = self.make_background()
        try:
            cutoff = time.monotonic()
            row = monitor.fence(cutoff, cutoff + .5)
            self.assertGreaterEqual(row["observed_monotonic"], cutoff)
            source.hold = True
            self.assertTrue(source.entered.wait(1))
            cutoff = time.monotonic()
            with self.assertRaises(TimeoutError):
                monitor.fence(cutoff, cutoff + .05)
            self.assertIn("final_coverage_timeout", monitor.state.summary()["violations"])
        finally:
            source.release.set()
            monitor.stop()
        self.assertFalse(monitor.sample()["activity_covered"])

    def test_previously_qualified_reader_overrun_latches_before_cache_expiry(self):
        source, monitor = self.make_background(max_read=.05, max_age=.2, max_gap=.2)
        try:
            self.assertTrue(monitor.sample()["ownership_verified"])
            source.hold = True
            self.assertTrue(source.entered.wait(1))
            threading.Event().wait(.08)
            self.assertFalse(monitor.sample()["activity_covered"])
            self.assertIn("source_read_deadline", monitor.state.summary()["violations"])
        finally:
            source.release.set()
            monitor.stop()

    def test_late_cleanup_contention_and_reader_death_cannot_recover(self):
        for death in (False, True):
            with self.subTest(reader_death=death):
                source, monitor = self.make_background()
                try:
                    source.hold = True
                    self.assertTrue(source.entered.wait(1))
                    if death:
                        source.die = True
                        source.release.set()
                        monitor.thread.join(timeout=1)
                        self.assertFalse(monitor.thread.is_alive())
                    else:
                        monitor.state.violation("foreign_during_cleanup")
                    with self.assertRaises(ValueError):
                        monitor.fence(time.monotonic(), time.monotonic() + .2)
                    self.assertFalse(monitor.sample()["ownership_verified"])
                finally:
                    source.release.set()
                    monitor.stop()

    def test_stop_before_start_start_failure_and_restart_fail_closed(self):
        monitor = BoundedMonitor(Mock(), None)
        monitor.stop()
        with self.assertRaises(ValueError):
            monitor.start()
        monitor = BoundedMonitor(Mock(), None)
        with patch.object(threading.Thread, "start", side_effect=RuntimeError("CPU fixture")):
            with self.assertRaises(RuntimeError):
                monitor.start()
        monitor.stop()
        self.assertFalse(monitor.sample()["activity_covered"])
        self.assertIn("reader_start_failed", monitor.state.summary()["violations"])

    def test_ownership_adapter_requires_exact_roots_and_latches_failed_cleanup(self):
        monitor = BoundedMonitor(Mock(), grant(), clock=self.clock, registry=self.registry)
        monitor.state = self.state  # Pure CPU state; no background I/O in this fixture.
        lease = PreserveRuntimeLease(self.state.sample, self.clock, ownership=monitor)
        self.prime()
        lease.acquire()
        lease.register_worker(asdict(WORKER))
        self.assertTrue(self.registry.contains(asdict(WORKER)))
        with self.assertRaises(ValueError):
            lease.register_worker(dict(asdict(WORKER), pid=21))
        lease.release_worker(asdict(WORKER), verified=False)
        self.assertIn("private_cleanup_unverified", self.state.summary()["violations"])
        with self.assertRaises(ValueError):
            lease.verify_restored()
        # A new sampler cannot be substituted to bypass the original generation.
        no_registry = PreserveRuntimeLease(self.state.sample, self.clock)
        with self.assertRaises(ValueError):
            no_registry.register_worker(asdict(WORKER))

    def test_background_cache_is_nonblocking_and_hung_reader_is_not_retried(self):
        entered, release = threading.Event(), threading.Event()
        class Blocked:
            calls = 0
            def read(self, timeout):
                self.calls += 1
                entered.set()
                release.wait(2)
                raise TimeoutError("CPU double")
        source = Blocked()
        monitor = BoundedMonitor(source, None, interval=.01).start()
        try:
            self.assertTrue(entered.wait(1))
            start = time.monotonic()
            for _ in range(100):
                self.assertFalse(monitor.sample()["ownership_verified"])
            self.assertLess(time.monotonic() - start, .2)
            with self.assertRaises(RuntimeError):
                monitor.stop(timeout=.01)
            self.assertEqual(source.calls, 1)
        finally:
            release.set()
            monitor.stop()
        self.assertFalse(monitor.sample()["activity_covered"])
        with self.assertRaises(ValueError):
            monitor.start()

    def test_bounded_probe_snapshot_has_no_authority_or_complete_interval_claim(self):
        controller = Mock(pid=10)
        controller.create_time.return_value = 100.
        controller.exe.return_value = str(Path("C:/controller/python.exe").resolve())
        owner = ProcessIdentity(10, 100., controller.exe())
        output = [Mock(returncode=0, stdout="GPU-fixture\n"), Mock(returncode=0, stdout="")]
        with patch("subprocess.run", side_effect=output), (
                patch("psutil.Process", return_value=controller)), (
                patch("psutil.net_connections", return_value=[])):
            probe = ReadOnlyProbe(Path("fixture-installation"), owner)
            row = probe.read(timeout=.75)
        self.assertEqual(row["devices"], ["GPU-fixture"])
        self.assertFalse(row["coverage"]["complete"])
        state = MonitorState(None)
        # Source call was before monitor creation: cannot be relabelled fresh admission.
        state.observe(row)
        self.assertFalse(state.sample()["ownership_verified"])
