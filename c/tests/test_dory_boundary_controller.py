import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import openai_server as gateway
from family_registry import family_by_id
from test_openai_server import FakeProcess
from tools import dory_serving_boundary as boundary
from tools import dory_boundary_controller as controller


class Clock:
    now = 0.
    def __call__(self):
        return self.now


class Lease:
    def __init__(self, clock):
        self.clock, self.calls, self.samples, self.mutation = clock, [], 0, None

    def acquire(self):
        self.calls.append("acquire")

    def sample(self):
        self.samples += 1
        row = dict(ownership_verified=True, exclusive_gpu=True, activity_covered=True,
                   installed_idle=True, active=0, queued=0, foreign_compute=False,
                   coverage_latched=True, violations=0, monitor_generation=1,
                   observed_monotonic=self.clock(), runtime_state={"model": "original", "tier": "cpu"},
                   activity_epoch={"admitted": 0, "restarts": 0})
        if self.mutation:
            self.mutation(row, self.samples)
        return row

    def restore(self):
        self.calls.append("restore")

    def verify_restored(self):
        self.calls.append("verify")

    def finalize_coverage(self, cutoff, deadline):
        if self.clock() >= deadline:
            raise TimeoutError("fixture fence deadline")
        self.fence_cutoff = cutoff


def worker_result(spec):
    turns, prefix = [], []
    for i, (label, body) in enumerate(zip(("warmup", "miss", "hit"), spec["bodies"])):
        prompt, _ = boundary.prepare(body)
        n = 19 if i == 0 else (34 if spec["history"] == "short" else 1314)
        stats = dict(prompt_tokens=n, completion_tokens=32, length_limited=True)
        visible = dict(text_sha256=boundary.text_hash("fixture"), ttft_seconds=.01,
                       total_seconds=.1, finish_reason="length",
                       usage=dict(prompt_tokens=n, completion_tokens=32, total_tokens=n + 32))
        contract = dict(prompt_sha256=boundary.text_hash(prompt), prompt_bytes=len(prompt.encode()),
                        maximum=32, temperature=0., top_p=1., cache_slot=0, grammar=None, logprobs=0)
        turns.append(dict(label=label, contract=contract, stats=stats, visible=visible,
                          raw_text_sha256=boundary.text_hash("fixture"),
                          native_boundaries=dict(accept_seconds=.001, callback_seconds=[.002],
                                                 engine_seconds=.003),
                          scheduler_seconds=dict(queue_wait_seconds=.0001, slot_duration_seconds=.1,
                                                 first_output_seconds=.002, engine_call_seconds=.003)))
        prefix.append(f"[Dory prefix] prompt={n} reused={n if label == 'hit' else 0} "
                      "snapshot_bytes=4 device_bytes=8")
    return dict(identity=copy.deepcopy(spec["identity"]), settings=copy.deepcopy(spec["settings"]),
                turns=turns, prefix_lines=prefix, readiness_seconds=.01,
                cleanup=dict(verified=True))


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(gateway, "ARCH", "dory"))
        self.enterContext(patch.object(gateway, "CHAT_FLAVOR", None))
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.snapshot = self.folder / "snapshot"
        self.snapshot.mkdir()
        for name in ("engine.exe", "coli_cuda.dll", "original.gguf"):
            (self.folder / name).write_bytes(b"CPU fixture, not native compute")
        (self.snapshot / "config.json").write_text(json.dumps(
            {"model_type": "dory", "colibri_gguf": {"mode": "link",
             "source": str(self.folder / "original.gguf")}}))
        (self.snapshot / "tokenizer.json").write_text("{}")
        self.paths = dict(engine=self.folder / "engine.exe", backend=self.folder / "coli_cuda.dll",
                          model=self.folder / "original.gguf", config=self.snapshot / "config.json",
                          tokenizer=self.snapshot / "tokenizer.json", worker=Path(controller.__file__),
                          observer=Path(boundary.__file__), gateway=Path(gateway.__file__))
        pins = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in self.paths.items()}
        self.seal = controller.seal_files(self.paths, pins)
        self.settings = boundary.environment_contract(dict(boundary.REQUIRED_ENV, THREADS="8",
                                                           SNAP=str(self.snapshot), COLI_DEBUG="0"))
        self.clock = Clock()
        self.lease = Lease(self.clock)
        self.contents = dict(short="List the integers 1 through 50.",
                             long="Reference item: alpha beta gamma delta.\n" * 160 +
                             "List the integers 1 through 50.")
        self.output = self.folder / "receipt.json"

    def run_case(self, worker=None, lease=None):
        return controller.run_campaign(
            lease or self.lease, worker or (lambda spec, deadline, check: worker_result(spec)),
            self.seal, self.settings, self.contents, self.output, clock=self.clock)

    def test_balanced_caps_prefixes_and_restoration(self):
        receipt = self.run_case()
        self.assertTrue(receipt["passed"])
        self.assertEqual((receipt["starts"], receipt["timed_requests"], receipt["timed_tokens"]),
                         (8, 16, 512))
        self.assertEqual(sum(len(w["prefix"]) for w in receipt["workers"]), 24)
        self.assertEqual(receipt["reserved_timed_requests"], 16)
        self.assertEqual(receipt["scheduled_warmups"], 8)
        self.assertEqual(self.lease.calls, ["acquire", "restore", "verify"])
        for history in self.contents:
            self.assertEqual([w["path"] for w in receipt["workers"] if w["history"] == history],
                             ["native", "http", "http", "native"])

    def test_resource_failures_stop_before_start_and_restore(self):
        bad = dict(ownership_verified=False, exclusive_gpu=False, activity_covered=False,
                   installed_idle=False, active=1, queued=1, foreign_compute=True,
                   coverage_latched=False, violations=1,
                   observed_monotonic=-10.)
        for key, value in bad.items():
            with self.subTest(key=key):
                self.output.unlink(missing_ok=True)
                self.lease = Lease(self.clock)
                self.lease.mutation = lambda row, n, k=key, v=value: row.update({k: v})
                with self.assertRaises(ValueError):
                    self.run_case()
                receipt = json.loads(self.output.read_text())
                self.assertEqual(receipt["starts"], 0)
                self.assertFalse(receipt["passed"])
                self.assertEqual(self.lease.calls[-2:], ["restore", "verify"])

    def test_mid_worker_user_activity_deadline_and_failure_no_retry(self):
        for kind in ("activity", "deadline", "exception", "cleanup_coverage"):
            with self.subTest(kind=kind):
                self.output.unlink(missing_ok=True)
                self.clock.now = 0.
                self.lease = Lease(self.clock)
                def worker(spec, deadline, checkpoint):
                    if kind == "activity":
                        self.lease.mutation = lambda row, n: row.update(activity_epoch={"admitted": 1})
                        checkpoint()
                    elif kind == "deadline":
                        self.clock.now = deadline
                        checkpoint()
                    elif kind == "cleanup_coverage":
                        self.lease.mutation = lambda row, n: row.update(violations=1)
                        return worker_result(spec)
                    else:
                        raise RuntimeError("CPU synthetic worker failure")
                with self.assertRaises((ValueError, TimeoutError, RuntimeError)):
                    self.run_case(worker)
                receipt = json.loads(self.output.read_text())
                self.assertEqual(receipt["starts"], 1)
                self.assertFalse(receipt["passed"])
                self.assertTrue(receipt["lifecycle"]["restored"])

    def test_worker_identity_settings_prefix_and_output_rejections(self):
        mutations = {
            "identity": lambda r: r["identity"].update(engine="wrong"),
            "environment": lambda r: r["settings"].update(CTX="1024"),
            "prefix": lambda r: r["prefix_lines"].pop(),
            "dispatch": lambda r: r["turns"][1]["contract"].update(temperature=.7),
            "history": lambda r: r["turns"][1]["stats"].update(prompt_tokens=3000),
            "output": lambda r: r["turns"][1]["visible"].update(text_sha256="wrong"),
            "raw": lambda r: r["turns"][1].update(raw_text_sha256="wrong"),
            "finish": lambda r: r["turns"][1]["visible"].update(finish_reason="stop"),
            "native_timing": lambda r: r["turns"][1].pop("native_boundaries"),
            "scheduler": lambda r: r["turns"][1].pop("scheduler_seconds"),
            "readiness": lambda r: r.pop("readiness_seconds"),
            "cleanup": lambda r: r["cleanup"].update(verified=False),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                self.output.unlink(missing_ok=True)
                self.lease = Lease(self.clock)
                def worker(spec, deadline, check):
                    r = worker_result(spec)
                    if spec["path"] == "http":
                        mutate(r)
                    return r
                with self.assertRaises(ValueError):
                    self.run_case(worker)
                receipt = json.loads(self.output.read_text())
                self.assertLessEqual(receipt["starts"], 2)
                self.assertFalse(receipt["passed"])
                self.assertTrue(receipt["lifecycle"]["restored"])

    def test_acquire_partial_failure_and_restore_failure_remain_failures(self):
        for phase in ("acquire", "restore", "verify_restored", "finalize_coverage"):
            with self.subTest(phase=phase):
                self.output.unlink(missing_ok=True)
                lease = Lease(self.clock)
                setattr(lease, phase, lambda *args: (_ for _ in ()).throw(RuntimeError("synthetic " + phase)))
                with self.assertRaises(RuntimeError):
                    self.run_case(lease=lease)
                receipt = json.loads(self.output.read_text())
                self.assertFalse(receipt["passed"])
                self.assertTrue(receipt["lifecycle"]["restore_attempted"])
                if phase not in ("acquire", "finalize_coverage"):
                    self.assertIn("restore_failure", receipt["lifecycle"])
                if phase == "finalize_coverage":
                    self.assertTrue(receipt["lifecycle"]["restored"])

    def test_artifact_pins_drift_overwrite_and_zero_mutation_lease(self):
        pins = {name: row["sha256"] for name, row in self.seal.items()}
        with self.assertRaises(ValueError):
            controller.seal_files(self.paths, dict(pins, model="wrong"))
        with self.assertRaises(ValueError):
            controller.seal_files({}, {})
        invalid_lease = Lease(self.clock)
        invalid_lease.finalize_coverage = None
        with self.assertRaises(ValueError):
            self.run_case(lease=invalid_lease)
        self.assertEqual(invalid_lease.calls, [])
        (self.folder / "original.gguf").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.run_case()
        self.assertEqual(self.lease.calls, [])
        lease = controller.PreserveRuntimeLease(self.lease.sample, self.clock)
        lease.acquire()
        lease.restore()
        lease.verify_restored()
        self.lease.mutation = lambda row, n: row.update(runtime_state={"model": "user-new-choice"})
        with self.assertRaises(ValueError):
            lease.verify_restored()

    def test_shared_monitor_dictionary_cannot_mutate_baseline(self):
        shared = self.lease.sample()
        self.lease.sample = lambda: shared
        def worker(spec, deadline, checkpoint):
            shared["activity_epoch"]["admitted"] += 1
            checkpoint()
        with self.assertRaisesRegex(ValueError, "user activity"):
            self.run_case(worker)
        self.assertFalse(json.loads(self.output.read_text())["passed"])
        shared["activity_epoch"]["admitted"] = 0
        preserve = controller.PreserveRuntimeLease(lambda: shared, self.clock)
        preserve.acquire()
        shared["runtime_state"]["model"] = "new-user-choice"
        with self.assertRaisesRegex(ValueError, "runtime selection"):
            preserve.verify_restored()
        self.assertEqual(shared["runtime_state"]["model"], "new-user-choice")

    def test_interrupt_during_finalization_never_publishes_success(self):
        for error in (KeyboardInterrupt, SystemExit):
            with self.subTest(error=error.__name__):
                self.output.unlink(missing_ok=True)
                lease = Lease(self.clock)
                lease.verify_restored = lambda: (_ for _ in ()).throw(error())
                with self.assertRaises(error):
                    self.run_case(lease=lease)
                row = json.loads(self.output.read_text())
                self.assertFalse(row["passed"])
                self.assertIn("restore_failure", row["lifecycle"])

    def test_actual_worker_session_native_http_with_real_mocked_transport(self):
        frames = []
        for path in ("native", "http"):
            with self.subTest(path=path):
                def respond(process, frame):
                    if frame.startswith(b"SUBMIT "):
                        rid = frame.split()[1]
                        process.stdout.feed(b"ACCEPT " + rid + b" 7\nDATA " + rid + b" 2\nok\n")
                        process.stdout.feed(b"DONE " + rid + b" STAT 1 50 0 1 7 0\n")
                process = FakeProcess(respond)
                with patch.object(gateway.subprocess, "Popen", return_value=process):
                    engine = gateway.Engine("fixture", "missing-model", max_tokens=32,
                                            family=family_by_id("dory"))
                spec = dict(path=path, private_api_key="CPU-fixture-only",
                            bodies=[boundary.request_body(t, "boundary-model")
                                    for t in ("neutral", "target", "target")])
                turns = controller.worker_session(spec, engine, gateway)
                self.assertEqual([t["label"] for t in turns], ["warmup", "miss", "hit"])
                self.assertTrue(engine.closed)
                submits = [f for f in process.writes if f.startswith(b"SUBMIT ")]
                expected = []
                for rid, body in enumerate(spec["bodies"], 1):
                    prompt, _ = boundary.prepare(body)
                    expected.append((f"SUBMIT {rid} 0 {len(prompt.encode())} 32 0 1\n" + prompt + "\n").encode())
                self.assertEqual(submits, expected)
                frames.append(submits)
                if path == "http":
                    self.assertTrue(all(t["scheduler_seconds"]["queue_wait_seconds"] >= 0 for t in turns))
        self.assertEqual(*frames)

    @unittest.skipUnless(sys.platform == "win32", "Job containment is Windows-only")
    def test_real_private_process_watchdog_and_descendant_cleanup(self):
        import psutil
        original = subprocess.Popen
        for hang in (False, True):
            with self.subTest(hang=hang):
                worker = controller.ProcessWorker(self.folder / ("hang" if hang else "success"),
                                                  interval=.05)
                pidfile = self.folder / "grandchild.pid"
                program = ("import json,sys,pathlib,subprocess,time\n"
                           f"sys.path.insert(0,{str(controller.ROOT)!r})\n"
                           "from tools.dory_boundary_controller import wait_for_start\n"
                           "wait_for_start(json.loads(pathlib.Path(sys.argv[2]).read_text()))\n"
                           + (f"p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);"
                              f"pathlib.Path({str(pidfile)!r}).write_text(str(p.pid));time.sleep(60)\n"
                              if hang else
                              "pathlib.Path(sys.argv[1]).write_text(json.dumps({'cpu_fixture':True}))\n"))
                def spawn(command, **kwargs):
                    return original([sys.executable, "-c", program, command[-1], command[-2]], **kwargs)
                registrations = []
                from tools.dory_boundary_monitor import WorkerRegistry
                registry = WorkerRegistry()
                def checkpoint():
                    pass
                def register(identity):
                    registry.register(identity)
                    registrations.append(("register", identity))
                def release(identity, verified):
                    self.assertTrue(verified)
                    registry.release(identity)
                    registrations.append(("release", identity, verified))
                checkpoint.register_worker, checkpoint.release_worker = register, release
                original_write = Path.write_text
                def write_text(path, *args, **kwargs):
                    if path.name == "start.private":
                        self.assertTrue(registrations, "registration must precede native-spawn permission")
                        self.assertTrue(registry.contains(registrations[0][1]))
                    return original_write(path, *args, **kwargs)
                with patch.object(controller.subprocess, "Popen", side_effect=spawn), (
                        patch.object(Path, "write_text", new=write_text)):
                    if hang:
                        with self.assertRaises(TimeoutError):
                            worker({}, time.monotonic() + 1, checkpoint)
                    else:
                        row = worker({}, time.monotonic() + 10, checkpoint)
                        self.assertTrue(row["cpu_fixture"])
                        self.assertTrue(row["cleanup"]["verified"])
                self.assertEqual(registrations[0][0], "register")
                self.assertEqual(registrations[-1][0], "release")
                self.assertEqual(registrations[0][1], registrations[-1][1])
                self.assertTrue(registrations[-1][2])
                if hang:
                    self.assertTrue(pidfile.exists(), "fixture must actually create a grandchild")
                    self.assertFalse(psutil.pid_exists(int(pidfile.read_text())))

    @unittest.skipUnless(sys.platform == "win32", "Job containment is Windows-only")
    def test_early_bookkeeping_failure_reaps_exact_popen_child(self):
        import psutil
        original_popen, original_process = subprocess.Popen, psutil.Process
        children = []
        def spawn(command, **kwargs):
            child = original_popen([sys.executable, "-c", "import time;time.sleep(60)"], **kwargs)
            children.append(child)
            return child
        def inspect(pid=None, *args, **kwargs):
            if pid is not None:
                raise psutil.AccessDenied(pid)
            return original_process()
        worker = controller.ProcessWorker(self.folder / "bookkeeping")
        with patch.object(controller.subprocess, "Popen", side_effect=spawn), (
                patch.object(psutil, "Process", side_effect=inspect)):
            with self.assertRaises(psutil.AccessDenied):
                worker({}, time.monotonic() + 10, lambda: None)
        self.assertIsNotNone(children[0].poll())
