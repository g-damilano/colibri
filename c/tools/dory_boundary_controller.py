#!/usr/bin/env python3
"""Capped private orchestration for EXP-SERVE-BOUNDARY-001.

Library entry points deliberately require an explicit resource/lifecycle adapter.
There is no CLI which implicitly leases a GPU or stops an installed runtime.
"""
from contextlib import contextmanager
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.dory_serving_boundary import (
    Boundary, ObservedEngine, PrefixCapture, SSECapture, environment_contract,
    native_turn, prepare, request_body, text_hash, verify_http_turn,
)

MAX_STARTS, MAX_REQUESTS, MAX_TOKENS, MAX_SECONDS = 8, 16, 512, 300
REQUIRED_FILES = {"engine", "backend", "model", "config", "tokenizer", "gateway", "worker", "observer"}
CONTRACT_KEYS = ("prompt_sha256", "prompt_bytes", "maximum", "temperature",
                 "top_p", "cache_slot", "grammar", "logprobs")


def schedule():
    rows = []
    for repeat in (0, 1):
        for history in (("short", "long") if repeat == 0 else ("long", "short")):
            for path in (("native", "http") if repeat == 0 else ("http", "native")):
                rows.append(dict(repeat=repeat, history=history, path=path))
    return rows


def seal_files(paths, expected):
    """Hash pinned files once; full model hashing is outside the GPU lease."""
    if not REQUIRED_FILES <= set(paths) or set(paths) != set(expected):
        raise ValueError("complete externally pinned artifact manifest required")
    result = {}
    for name, path in sorted(paths.items()):
        path = Path(path).resolve()
        before = path.stat()
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        stat = path.stat()
        if ((before.st_size, before.st_mtime_ns, before.st_dev, before.st_ino) !=
                (stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino)
                or sha != expected[name]):
            raise ValueError("artifact pin mismatch or file changed during hash")
        result[name] = dict(path=str(path), sha256=sha, size=stat.st_size,
                            mtime_ns=stat.st_mtime_ns, device=stat.st_dev, inode=stat.st_ino)
    return result


def check_seal(seal):
    # This detects ordinary drift, not adversarial replacement with forged metadata.
    for row in seal.values():
        stat = Path(row["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino) != (
                row["size"], row["mtime_ns"], row["device"], row["inode"]):
            raise ValueError("pinned artifact changed")


def validate_plan_files(seal, settings):
    import openai_server as gateway
    from tools import dory_serving_boundary as observer
    from tools.dory_sampling_turn_run import verify_snapshot
    if not REQUIRED_FILES <= set(seal):
        raise ValueError("incomplete pinned manifest")
    check_seal(seal)
    snapshot = Path(settings["SNAP"]).resolve()
    expected = {"gateway": Path(gateway.__file__).resolve(),
                "worker": Path(__file__).resolve(), "observer": Path(observer.__file__).resolve(),
                "config": snapshot / "config.json", "tokenizer": snapshot / "tokenizer.json"}
    if any(Path(seal[name]["path"]).resolve() != path for name, path in expected.items()):
        raise ValueError("loaded Python/snapshot provenance differs")
    if Path(seal["engine"]["path"]).parent != Path(seal["backend"]["path"]).parent:
        raise ValueError("backend must be beside the pinned engine")
    verify_snapshot(snapshot, Path(seal["model"]["path"]))


def require_idle(sample, baseline=None, now=None):
    """Require affirmative observations; missing/unknown is HOLD, never false."""
    for key in ("ownership_verified", "exclusive_gpu", "activity_covered", "installed_idle",
                "coverage_latched"):
        if sample.get(key) is not True:
            raise ValueError("resource admission HOLD: " + key)
    if any(type(sample.get(k)) is not int or sample[k] != 0 for k in ("active", "queued")):
        raise ValueError("user work active or queued")
    observed = sample.get("observed_monotonic")
    if (type(observed) not in (int, float) or not math.isfinite(observed)
            or now is None or not 0 <= now - observed <= 1):
        raise ValueError("stale/unknown resource observation")
    if sample.get("foreign_compute") is not False:
        raise ValueError("foreign GPU activity")
    if type(sample.get("violations")) is not int or sample["violations"] != 0:
        raise ValueError("latched activity/coverage violation")
    if baseline is not None:
        if sample.get("runtime_state") != baseline["runtime_state"]:
            raise ValueError("runtime selection/configuration changed")
        if sample.get("activity_epoch") != baseline["activity_epoch"]:
            raise ValueError("user activity invalidated campaign")
        if sample.get("monitor_generation") != baseline["monitor_generation"]:
            raise ValueError("activity monitor restarted or reset")
    if any(k not in sample for k in ("runtime_state", "activity_epoch", "monitor_generation")):
        raise ValueError("missing preservation/activity provenance")


class PreserveRuntimeLease:
    """Zero-installed-mutation adapter; sampler must own a qualified live monitor.

    No stop/reload/model-selection calls. If user state changes, report failure
    and preserve the newer choice instead of overwriting it to fake restoration.
    """
    def __init__(self, sampler, clock=time.monotonic, ownership=None):
        self.sampler, self.clock, self.original = sampler, clock, None
        self.ownership = ownership

    def register_worker(self, identity):
        if self.ownership is None:
            raise ValueError("explicit monitor worker registry required")
        self.ownership.register_worker(identity)

    def release_worker(self, identity, verified):
        if self.ownership is None:
            raise ValueError("explicit monitor worker registry required")
        self.ownership.release_worker(identity, verified)

    def finalize_coverage(self, cutoff, deadline):
        if self.ownership is None:
            raise ValueError("explicit live-monitor finalization fence required")
        self.ownership.fence(cutoff, deadline)

    def acquire(self):
        self.original = copy.deepcopy(self.sample())
        require_idle(self.original, now=self.clock())

    def sample(self):
        sample = self.sampler()
        if self.original is not None:
            require_idle(sample, self.original, now=self.clock())
        return sample

    def restore(self):
        pass  # No installed mutation was performed, so none may be "undone".

    def verify_restored(self):
        if self.original is None:
            raise ValueError("initial preservation state unknown")
        require_idle(self.sample(), self.original, now=self.clock())


@contextmanager
def lifecycle(adapter, receipt):
    """Acquire/restore through an explicitly supplied, separately qualified adapter.

    Set acquired before calling acquire: even a partially failed handoff must
    invoke restore. restore must preserve newer user choices, not force a reset.
    Cleanup failure is a hard failure, never hidden by a successful measurement.
    """
    receipt["restore_attempted"] = False
    try:
        adapter.acquire()
        yield
    except BaseException as error:
        receipt["work_failure"] = dict(type=type(error).__name__, message=str(error))
        raise
    finally:
        receipt["restore_attempted"] = True
        try:
            adapter.restore()
            adapter.verify_restored()
            receipt["restored"] = True
        except BaseException as error:
            receipt["restore_failure"] = dict(type=type(error).__name__, message=str(error))
            raise


def verify_worker(row, spec, identity):
    if row.get("identity") != identity or row.get("settings") != spec["settings"]:
        raise ValueError("worker artifact/settings identity mismatch")
    ready = row.get("readiness_seconds")
    if type(ready) not in (int, float) or not math.isfinite(ready) or not 0 <= ready < MAX_SECONDS:
        raise ValueError("missing/invalid engine readiness timing")
    if row.get("cleanup", {}).get("verified") is not True:
        raise ValueError("private worker cleanup not verified")
    turns = row.get("turns", [])
    if len(turns) != 3:
        raise ValueError("warmup/miss/hit turn count mismatch")
    expected = []
    for index, (label, body) in enumerate(zip(("warmup", "miss", "hit"), spec["bodies"])):
        prompt, _ = prepare(body)
        turn = turns[index]
        if turn.get("label") != label or turn["contract"]["prompt_sha256"] != text_hash(prompt):
            raise ValueError("rendered prompt/turn mismatch")
        contract = turn["contract"]
        if (contract["prompt_bytes"] != len(prompt.encode("utf-8"))
                or contract["maximum"] != 32 or contract["temperature"] != 0
                or contract["top_p"] != 1 or contract["cache_slot"] != 0
                or contract["grammar"] is not None or contract["logprobs"] != 0):
            raise ValueError("effective generation settings mismatch")
        stats = turn["stats"]
        if (type(stats["prompt_tokens"]) is not int or stats["prompt_tokens"] <= 0
                or type(stats["completion_tokens"]) is not int
                or not 0 < stats["completion_tokens"] <= 32):
            raise ValueError("invalid native token counts")
        timing = turn.get("native_boundaries", {})
        callbacks = timing.get("callback_seconds")
        accept, end = timing.get("accept_seconds"), timing.get("engine_seconds")
        if (not isinstance(callbacks, list) or not callbacks
                or any(type(x) not in (int, float) or not math.isfinite(x)
                       for x in [accept, end, *callbacks])
                or not 0 <= accept <= callbacks[0] <= callbacks[-1] <= end
                or callbacks != sorted(callbacks)):
            raise ValueError("missing/invalid native boundary ordering")
        n = stats["prompt_tokens"]
        if index and ((spec["history"] == "short" and n > 128) or
                      (spec["history"] == "long" and not 1025 <= n <= 2016)):
            raise ValueError("declared history block not exercised")
        expected.append(dict(label=label, prompt_tokens=stats["prompt_tokens"],
                             expected_prefix="hit" if label == "hit" else "miss"))
        if spec["path"] == "http":
            verify_http_turn(turn["visible"], {"stats": stats})
            times = turn.get("scheduler_seconds", {})
            if any(type(times.get(k)) not in (int, float) or not math.isfinite(times[k])
                   or times[k] < 0 for k in
                   ("queue_wait_seconds", "slot_duration_seconds", "first_output_seconds", "engine_call_seconds")):
                raise ValueError("missing/invalid private scheduler timings")
        elif turn["visible"]["finish_reason"] != ("length" if stats["length_limited"] else "stop"):
            raise ValueError("native finish mismatch")
        visible = turn["visible"]
        if not (0 <= visible["ttft_seconds"] <= visible["total_seconds"] < MAX_SECONDS):
            raise ValueError("invalid visible timing")
    # The two timed turns must really be exact repeats; warmup must be distinct.
    if (turns[1]["contract"]["prompt_sha256"] != turns[2]["contract"]["prompt_sha256"]
            or turns[0]["contract"]["prompt_sha256"] == turns[1]["contract"]["prompt_sha256"]):
        raise ValueError("invalid warmup/target order")
    parser = PrefixCapture()
    for line in row.get("prefix_lines", []):
        parser.feed_line(line.encode("utf-8"))
    return parser.associate(expected)


def matched_pair(a, b):
    for left, right in zip(a["turns"][1:], b["turns"][1:]):
        if any(left["contract"][k] != right["contract"][k] for k in CONTRACT_KEYS):
            raise ValueError("native/HTTP prompt or settings mismatch")
        for key in ("prompt_tokens", "completion_tokens", "length_limited"):
            if left["stats"][key] != right["stats"][key]:
                raise ValueError("native/HTTP token/stop mismatch")
        for key in ("text_sha256", "finish_reason"):
            if left["visible"][key] != right["visible"][key]:
                raise ValueError("native/HTTP visible output mismatch")
        if left["raw_text_sha256"] != right["raw_text_sha256"]:
            raise ValueError("native/HTTP raw callback mismatch")


def run_campaign(adapter, worker, seal, settings, contents, output, clock=time.monotonic):
    """Eight starts,16 timed requests,512 timed output tokens maximum. No retries."""
    output = Path(output)
    if output.exists():
        raise ValueError("refuse to overwrite campaign evidence")
    if set(contents) != {"short", "long"} or contents["short"] == contents["long"]:
        raise ValueError("two distinct workload histories required")
    if not callable(getattr(adapter, "finalize_coverage", None)):
        raise ValueError("qualified monitor finalization fence required before acquisition")
    if environment_contract(settings) != settings:
        raise ValueError("settings must be a canonical effective environment")
    if settings.get("COLI_DEBUG") != "0":
        raise ValueError("explicit COLI_DEBUG=0 required")
    if "Neutral warmup: say ready." in contents.values():
        raise ValueError("warmup must be distinct from targets")
    validate_plan_files(seal, settings)
    identity = {name: row["sha256"] for name, row in seal.items()}
    receipt = dict(passed=False, identity=identity, settings=settings, workers=[],
                   starts=0, timed_requests=0, timed_tokens=0, lifecycle={},
                   reserved_timed_requests=0, scheduled_warmups=0, warmup_tokens=0)
    # Reserve the explicit destination before acquisition; never replace an
    # unrelated concurrently-created receipt or a preexisting scratch file.
    with output.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream)
    started = clock()
    deadline = started + MAX_SECONDS
    baseline = None

    def save():
        temp = output.with_suffix(".tmp")
        with temp.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(receipt, indent=2) + "\n")
        temp.replace(output)

    def checkpoint():
        if clock() >= deadline:
            raise TimeoutError("campaign deadline reached")
        check_seal(seal)
        sample = adapter.sample()
        require_idle(sample, baseline, now=clock())
        return sample

    if callable(getattr(adapter, "register_worker", None)) and callable(
            getattr(adapter, "release_worker", None)):
        checkpoint.register_worker = adapter.register_worker
        checkpoint.release_worker = adapter.release_worker

    try:
        with lifecycle(adapter, receipt["lifecycle"]):
            baseline = copy.deepcopy(checkpoint())
            receipt["admission"] = baseline
            for slot in schedule():
                checkpoint()
                if receipt["starts"] >= MAX_STARTS or receipt["timed_requests"] + 2 > MAX_REQUESTS:
                    raise ValueError("campaign start/request cap")
                if receipt["timed_tokens"] + 64 > MAX_TOKENS:
                    raise ValueError("campaign token cap")
                receipt["starts"] += 1  # Count attempted starts, including failed ones.
                receipt["reserved_timed_requests"] += 2
                receipt["scheduled_warmups"] += 1
                spec = dict(slot, identity=identity, seal=seal, settings=settings,
                            bodies=[request_body("Neutral warmup: say ready.", "boundary-model"),
                                    request_body(contents[slot["history"]], "boundary-model"),
                                    request_body(contents[slot["history"]], "boundary-model")])
                save()
                row = worker(spec, deadline, checkpoint)
                checkpoint()
                receipt["pending_worker"] = row
                row["prefix"] = verify_worker(row, spec, identity)
                row.update(slot)
                receipt["workers"].append(row)
                receipt.pop("pending_worker")
                receipt["timed_requests"] += 2
                receipt["timed_tokens"] += sum(t["stats"]["completion_tokens"] for t in row["turns"][1:])
                receipt["warmup_tokens"] += row["turns"][0]["stats"]["completion_tokens"]
                peers = [r for r in receipt["workers"] if r["history"] == slot["history"]
                         and r["repeat"] == slot["repeat"]]
                if len(peers) == 2:
                    matched_pair(*peers)
                save()
        cutoff = clock()
        if not callable(getattr(adapter, "finalize_coverage", None)):
            raise ValueError("monitor finalization fence missing")
        adapter.finalize_coverage(cutoff, deadline)
        checkpoint()  # Evidence must cover the recorded cleanup/restoration cutoff.
        if clock() >= deadline:
            raise TimeoutError("campaign deadline reached during finalization")
        receipt["passed"] = True
    except BaseException as error:
        receipt["passed"] = False
        receipt["failure"] = dict(type=type(error).__name__, message=str(error))
        raise
    finally:
        receipt["elapsed_seconds"] = clock() - started
        save()
    return receipt


class ProcessWorker:
    """Private process watchdog. Kill only the exact process family we created.

    Engine owns a Windows kill-on-close Job; recorded descendants are also
    identity-checked on cleanup. Deadline cleanup time is reported separately
    by callers, not silently counted as successful measurement.
    """
    def __init__(self, directory, clock=time.monotonic, interval=.25):
        self.directory, self.clock, self.interval = Path(directory), clock, interval
        self.directory.mkdir(exist_ok=False)
        self.index = 0

    def __call__(self, spec, deadline, checkpoint):
        import psutil
        if sys.platform != "win32":
            raise ValueError("private Job containment is not yet qualified on this platform")
        self.index += 1
        root = self.directory / str(self.index)
        root.mkdir()
        config, result = root / "input.private.json", root / "output.private.json"
        config.write_text(json.dumps(spec), encoding="utf-8")
        owned, parent, job, result_doc = {}, None, None, None
        registered_identity = None
        # Import before spawn so Windows job assignment is immediate.
        if sys.platform == "win32":
            from openai_server import _win_kill_on_close_job
        with (root / "controller.stdout.private").open("xb") as stdout, (
                root / "controller.stderr.private").open("xb") as stderr:
            controller = psutil.Process()
            import secrets
            gate = root / "start.private"
            nonce = secrets.token_hex(24)
            spec = dict(spec, parent_pid=controller.pid, parent_created=controller.create_time(),
                        start_gate=str(gate), start_nonce=nonce)
            config.write_text(json.dumps(spec), encoding="utf-8")
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                        "--worker", str(config), str(result)],
                                       stdout=stdout, stderr=stderr)
            try:
                parent = psutil.Process(process.pid)
                owned[parent.pid] = parent.create_time()
                if sys.platform == "win32":
                    job = _win_kill_on_close_job(process.pid)
                    if job is None:
                        raise ValueError("private worker Job ownership unavailable")
                if not callable(getattr(checkpoint, "register_worker", None)) or not callable(
                        getattr(checkpoint, "release_worker", None)):
                    raise ValueError("monitor ownership registration is not wired")
                registered_identity = dict(pid=parent.pid, created=parent.create_time(),
                                           executable=str(Path(parent.exe()).resolve()))
                checkpoint.register_worker(registered_identity)
                gate.write_text(nonce, encoding="ascii")  # Worker cannot spawn an Engine before this.
                while True:
                    remaining = deadline - self.clock()
                    if remaining <= 0:
                        raise TimeoutError("private worker deadline reached")
                    try:
                        for child in parent.children(recursive=True):
                            owned.setdefault(child.pid, child.create_time())
                    except psutil.NoSuchProcess:
                        pass
                    checkpoint()
                    remaining = deadline - self.clock()
                    if remaining <= 0:
                        raise TimeoutError("private worker deadline reached after resource check")
                    try:
                        code = process.wait(timeout=min(self.interval, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
                if code != 0 or not result.exists():
                    raise ValueError("private worker failed; retain private logs")
                result_doc = json.loads(result.read_text(encoding="utf-8"))
                return result_doc
            finally:
                cleanup_started = self.clock()
                errors = []
                if job is not None:
                    try:
                        terminate_job(job)
                    except Exception as error:
                        errors.append(str(error))
                # Exact Popen handle remains ours even if psutil bookkeeping failed.
                if process.poll() is None:
                    process.kill()
                surviving = []
                for pid, created in reversed(list(owned.items())):
                    try:
                        child = psutil.Process(pid)
                        if child.create_time() == created and child.is_running():
                            child.kill()
                            surviving.append(child)
                    except psutil.NoSuchProcess:
                        pass
                    except psutil.Error as error:
                        errors.append(type(error).__name__)
                process.wait(timeout=10)
                _, alive = psutil.wait_procs(surviving, timeout=10)
                if alive:
                    errors.append("private process survivors; cleanup incomplete")
                if result_doc is not None:
                    result_doc["cleanup"] = dict(seconds=self.clock() - cleanup_started,
                                                tracked_processes=len(owned), verified=not errors)
                if registered_identity is not None:
                    try:
                        checkpoint.release_worker(registered_identity, not errors)
                    except Exception as error:
                        errors.append("worker registry release: " + type(error).__name__)
                if errors:
                    raise ValueError("; ".join(errors))


def terminate_job(job):
    """Terminate and verify every Windows Job member, not just sampled descendants."""
    import ctypes
    from ctypes import wintypes
    class Accounting(ctypes.Structure):
        _fields_ = [(name, ctypes.c_longlong) for name in
                    ("user", "kernel", "period_user", "period_kernel")] + [
                        (name, wintypes.DWORD) for name in
                        ("faults", "total", "active", "terminated")]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    try:
        if not kernel.TerminateJobObject(job, 1):
            raise ValueError("private Job termination failed")
        deadline = time.monotonic() + 10
        while True:
            account = Accounting()
            if not kernel.QueryInformationJobObject(job, 1, ctypes.byref(account),
                                                     ctypes.sizeof(account), None):
                raise ValueError("private Job membership verification failed")
            if account.active == 0:
                break
            if time.monotonic() >= deadline:
                raise ValueError("private Job still has live members")
            time.sleep(.01)
    finally:
        if not kernel.CloseHandle(job):
            raise ValueError("private Job handle cleanup failed")


def wait_for_start(spec):
    """No Engine/native-child code runs before parent has assigned Job containment."""
    import psutil
    parent = psutil.Process(spec["parent_pid"])
    if parent.create_time() != spec["parent_created"]:
        raise ValueError("controller PID was reused")
    deadline = time.monotonic() + 10
    gate = Path(spec["start_gate"])
    while not gate.exists():
        if time.monotonic() >= deadline or not parent.is_running():
            raise ValueError("private start gate not granted")
        time.sleep(.01)
    if gate.read_text(encoding="ascii") != spec["start_nonce"]:
        raise ValueError("invalid private start gate")


def worker_session(spec, engine, gateway):
    """Actual private native/HTTP workload, reusable with CPU protocol doubles."""
    import threading
    from urllib.request import Request, urlopen
    observed = ObservedEngine(engine)
    server = thread = None
    rows = []
    try:
        if spec["path"] == "http":
            server = gateway.APIServer(("127.0.0.1", 0), observed, "boundary-model",
                                       spec["private_api_key"], 32, kv_slots=1)
            thread = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
            thread.start()
        for label, body in zip(("warmup", "miss", "hit"), spec["bodies"]):
            if spec["path"] == "http":
                with server.scheduler.condition:
                    before = {k: v["sum"] for k, v in server.scheduler.timings.items()}
                capture = SSECapture()
                request = Request(f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                                  json.dumps(body).encode(), {
                                      "Content-Type": "application/json",
                                      "Authorization": "Bearer " + spec["private_api_key"]})
                with urlopen(request, timeout=MAX_SECONDS) as response:
                    capture.headers()
                    for line in response:
                        capture.feed_line(line)
                visible = capture.report()
                verify_http_turn(visible, observed.turns[-1])
                state = server.scheduler.snapshot()
                if (any(state[k] for k in ("active", "queued", "failed", "rejected", "cancelled", "timed_out"))
                        or state["admitted"] != len(rows) + 1 or state["completed"] != len(rows) + 1):
                    raise ValueError("private scheduler not successful/idle")
                with server.scheduler.condition:
                    scheduler_times = {k: v["sum"] - before[k]
                                       for k, v in server.scheduler.timings.items()}
            else:
                boundary, chunks = Boundary(), []
                def receive(text):
                    if text:
                        boundary.mark("content")
                        chunks.append(text)
                stats = native_turn(observed, body, receive)
                boundary.mark("complete")
                visible = dict(text_sha256=text_hash("".join(chunks)),
                               ttft_seconds=boundary.times("content")[0],
                               total_seconds=boundary.times("complete")[0],
                               finish_reason="length" if stats["length_limited"] else "stop")
            turn = observed.turns[-1]
            rows.append(dict(label=label, contract={k: turn[k] for k in CONTRACT_KEYS},
                             stats=turn["stats"], visible=visible, raw_text_sha256=turn["raw_text_sha256"],
                             native_boundaries={k: turn[k] for k in
                                                ("accept_seconds", "callback_seconds", "engine_seconds")}))
            if spec["path"] == "http":
                rows[-1]["scheduler_seconds"] = scheduler_times
    finally:
        if server is not None:
            server.scheduler.close()
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=5)
        engine.close()
    return rows


def _worker(config, destination):
    """Internal subprocess entry. Parent must already hold the resource lease."""
    import os
    import secrets
    import psutil
    import openai_server as gateway
    from family_registry import family_by_id
    from tools.dory_serving_boundary import capture_engine_stderr
    spec = json.loads(Path(config).read_text(encoding="utf-8"))
    parent = psutil.Process(os.getppid())
    if parent.pid != spec.get("parent_pid") or parent.create_time() != spec.get("parent_created"):
        raise ValueError("private controller identity missing/changed")
    validate_plan_files(spec["seal"], spec["settings"])
    gateway.ARCH, gateway.CHAT_FLAVOR = "dory", None
    spec["private_api_key"] = secrets.token_urlsafe(32)
    paths = spec["seal"]
    engine_path = Path(paths["engine"]["path"])
    snapshot = Path(spec["settings"]["SNAP"])
    from tools.dory_sampling_turn_run import verify_snapshot
    verify_snapshot(snapshot, Path(paths["model"]["path"]))
    if (Path(paths["config"]["path"]).resolve() != (snapshot / "config.json").resolve()
            or Path(paths["tokenizer"]["path"]).resolve() != (snapshot / "tokenizer.json").resolve()):
        raise ValueError("snapshot provenance differs from sealed files")
    stderr = Path(destination).with_suffix(".engine-stderr.private")
    env = dict(os.environ)
    env.pop("COLI_API_KEY", None)  # Never forward installed API credentials to a private engine.
    for key in list(env):
        if key.startswith(("DORY_", "COLI_CUDA_", "COLI_GPU_", "OMP_", "KMP_", "GOMP_")):
            env.pop(key)
    for key, value in spec["settings"].items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    env["COLI_DEBUG"] = "0"
    with capture_engine_stderr(engine_path, stderr):
        started = time.perf_counter()
        engine = gateway.Engine(engine_path, snapshot, max_tokens=32, env=env,
                                kv_slots=1, family=family_by_id("dory"))
        readiness_seconds = time.perf_counter() - started
        try:
            child = psutil.Process(engine.process.pid)
            actual = environment_contract(child.environ())
            if actual != spec["settings"] or Path(child.exe()).resolve() != engine_path.resolve():
                raise ValueError("actual private process/environment differs")
            modules = [Path(m.path).resolve() for m in child.memory_maps()
                       if Path(m.path).name.lower() == "coli_cuda.dll"]
            if modules != [Path(paths["backend"]["path"]).resolve()]:
                raise ValueError("actual loaded backend differs")
            turns = worker_session(spec, engine, gateway)
        finally:
            engine.close()
    check_seal(paths)
    prefix = [line for line in stderr.read_text(encoding="utf-8").splitlines()
              if line.startswith("[Dory prefix]")]
    result = dict(identity=spec["identity"], settings=actual, turns=turns, prefix_lines=prefix,
                  readiness_seconds=readiness_seconds)
    Path(destination).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("Library only: explicit qualified resource adapter required; no implicit live run")
    wait_for_start(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
    _worker(sys.argv[2], sys.argv[3])
