#!/usr/bin/env python3
"""Fail-closed, bounded, latched resource monitor for the private Dory controller.

An explicit coordinated grant is independent of idle telemetry. The strict
read-only probe classifies no foreign GPU attachment as harmless automatically.
Polling coverage is not a guarantee against an unobserved sub-poll burst.
"""
import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import threading
import time
import urllib.request
import uuid


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    created: float
    executable: str

    def valid(self):
        return (type(self.pid) is int and self.pid > 0
                and type(self.created) in (int, float) and math.isfinite(self.created)
                and self.created > 0 and isinstance(self.executable, str) and bool(self.executable))


@dataclass(frozen=True)
class ExclusiveGrant:
    """Caller-supplied authority, never inferred from samples or created by probe.

    `reference` names the explicit owner coordination receipt. All GPU devices
    must be covered; narrowing to one UUID needs separate mapping qualification.
    """
    reference: str
    controller: ProcessIdentity
    devices: tuple
    not_before: float
    expires: float
    coordinated: bool

    def valid(self, now):
        return (self.coordinated is True and isinstance(self.reference, str)
                and bool(self.reference.strip()) and self.controller.valid()
                and isinstance(self.devices, tuple) and bool(self.devices)
                and all(isinstance(x, str) and x for x in self.devices)
                and len(set(self.devices)) == len(self.devices)
                and all(type(x) in (int, float) and math.isfinite(x)
                        for x in (self.not_before, self.expires))
                and 0 < self.expires - self.not_before <= 360
                and self.not_before <= now < self.expires)


def _identity(value):
    if not isinstance(value, dict) or set(value) != {"pid", "created", "executable"}:
        return None
    result = ProcessIdentity(**value)
    return result if result.valid() else None


def _bounded(value, budget=None, depth=0):
    """Bound nested provider data before copying/publication; no custom objects."""
    budget = [512, 65536] if budget is None else budget
    budget[0] -= 1
    if budget[0] < 0 or depth > 8:
        return False
    if value is None or type(value) in (bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is str:
        budget[1] -= len(value) * 4
        return len(value) <= 4096 and budget[1] >= 0
    if type(value) is list:
        return len(value) <= 256 and all(_bounded(x, budget, depth + 1) for x in value)
    if type(value) is dict:
        return len(value) <= 32 and all(type(k) is str and _bounded(k, budget, depth + 1)
                                       and _bounded(v, budget, depth + 1) for k, v in value.items())
    return False


class WorkerRegistry:
    """Exact worker roots registered by the controller before its start gate."""
    def __init__(self, clock=time.monotonic):
        self.lock, self.roots, self.retired = threading.RLock(), {}, {}
        self.registrations = 0
        self.clock = clock

    def register(self, value):
        identity = _identity(value)
        if identity is None:
            raise ValueError("invalid worker identity")
        with self.lock:
            if self.roots:
                raise ValueError("only one private worker may be registered")
            if (identity.pid, identity.created) in self.retired:
                raise ValueError("a retired worker identity cannot be resurrected")
            if self.registrations >= 8:
                raise ValueError("worker registration cap; new campaign needs new generation")
            self.roots[identity.pid] = identity
            self.registrations += 1

    def contains(self, value):
        identity = _identity(value)
        with self.lock:
            return identity is not None and (
                self.roots.get(identity.pid) == identity or
                self.retired.get((identity.pid, identity.created), (None, None))[0] == identity)

    def authorizes(self, value, observation_begin):
        identity = _identity(value)
        with self.lock:
            if identity is None:
                return False
            if self.roots.get(identity.pid) == identity:
                return True
            retired, cutoff = self.retired.get((identity.pid, identity.created), (None, None))
            return retired == identity and observation_begin <= cutoff

    def release(self, value):
        with self.lock:
            identity = _identity(value)
            if identity is None or self.roots.get(identity.pid) != identity:
                raise ValueError("worker PID/creation identity differs")
            self.retired[(identity.pid, identity.created)] = (self.roots.pop(identity.pid), self.clock())


class MonitorState:
    """Pure state machine. Every failure is permanent within this generation."""
    def __init__(self, grant, clock=time.monotonic, registry=None, max_age=.9, max_gap=.75,
                 max_read=.5, max_lifetime=360):
        if not (0 < max_read <= max_age <= 1 and 0 < max_gap <= max_age
                and 0 < max_lifetime <= 360):
            raise ValueError("monitor bounds exceed controller contract")
        self.grant, self.clock = copy.deepcopy(grant), clock
        if self.grant is not None and not isinstance(self.grant, ExclusiveGrant):
            raise ValueError("explicit ExclusiveGrant or None required")
        self.registry = registry if registry is not None else WorkerRegistry(clock=clock)
        self.max_age, self.max_gap, self.max_read = max_age, max_gap, max_read
        self.max_lifetime = max_lifetime
        self.started = clock()
        self.generation = uuid.uuid4().hex
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.published = None
        self.invalidated = False
        self.read_overrun = False
        self.failures = {}
        self.latest = None
        self.baseline = None
        self.observations = 0
        self.last_finished = None
        self.coverage = None

    def violation(self, reason):
        self.invalidated = True  # Visible even while another thread owns publication lock.
        with self.lock:
            reason = reason[:80]
            if len(self.failures) >= 32 and reason not in self.failures:
                reason = "additional_violation_kinds"
            self.failures.setdefault(reason, self.clock())

    def observe(self, observation, call_started=None):
        if type(observation) is not dict or not _bounded(observation):
            self.violation("malformed_or_oversized_observation")
            return
        value = copy.deepcopy(observation)  # Bounded validation and copy outside publication lock.
        with self.lock:
            now = self.clock()
            if any(isinstance(observation.get(k), list) and len(observation[k]) > limit
                   for k, limit in (("devices", 16), ("gpu_processes", 256), ("events", 64))):
                self.violation("observation_size_limit")
                return
            begin, end = value.get("started_monotonic"), value.get("finished_monotonic")
            if (any(type(t) not in (int, float) or not math.isfinite(t) for t in (begin, end))
                    or not self.started <= begin <= end <= now
                    or now - begin > self.max_read
                    or (call_started is not None and
                        (begin < call_started or now - call_started > self.max_read))):
                self.violation("stale_or_unbounded_read")
                return
            if self.last_finished is not None and begin - self.last_finished > self.max_gap:
                self.violation("coverage_gap")
            if self.last_finished is not None and end < self.last_finished:
                self.violation("out_of_order_observation")
            self.last_finished = end
            self.observations += 1
            self.latest = value
            # Polling snapshots cannot attest complete interval coverage on WDDM.
            coverage = value.get("coverage")
            if not isinstance(coverage, dict) or coverage.get("complete") is not True:
                self.violation("interval_coverage_unknown")
            else:
                required = ("provider", "generation", "sequence", "begin", "end", "dropped")
                if (any(k not in coverage for k in required)
                        or not isinstance(coverage["provider"], str) or not coverage["provider"]
                        or not isinstance(coverage["generation"], str) or not coverage["generation"]
                        or type(coverage["sequence"]) is not int or coverage["sequence"] < 1
                        or type(coverage["dropped"]) is not int or coverage["dropped"] != 0
                        or any(type(coverage[k]) not in (int, float) or not math.isfinite(coverage[k])
                               for k in ("begin", "end"))
                        or not 0 <= coverage["begin"] <= begin <= end <= coverage["end"] <= now
                        or coverage["begin"] > (self.coverage["end"] if self.coverage else self.started)):
                    self.violation("invalid_interval_coverage")
                elif self.coverage is not None and (
                        coverage["provider"] != self.coverage["provider"]
                        or coverage["generation"] != self.coverage["generation"]
                        or coverage["sequence"] != self.coverage["sequence"] + 1
                        or coverage["end"] < self.coverage["end"]):
                    self.violation("interval_coverage_reset_or_gap")
                else:
                    self.coverage = copy.deepcopy(coverage)
            for key in ("query_ok", "ownership_verified", "installed_idle"):
                if value.get(key) is not True:
                    self.violation(key)
            for key in ("active", "queued"):
                if type(value.get(key)) is not int or value[key] != 0:
                    self.violation("installed_work")
            state, epoch = value.get("runtime_state"), value.get("activity_epoch")
            provenance = isinstance(state, dict) and isinstance(epoch, dict)
            if provenance and state.get("running") is False:
                absence = state.get("absence", {})
                provenance = (epoch.get("running") is False and
                              absence == dict(port=8001, listeners=0, scope="all_local_interfaces") and
                              isinstance(epoch.get("absence_generation"), str) and
                              isinstance(coverage, dict) and
                              epoch["absence_generation"] == coverage.get("generation"))
            elif provenance and state.get("running") is True:
                provenance = (
                    _identity(state.get("owner")) is not None and
                    _identity(epoch.get("owner")) == _identity(state.get("owner")) and
                    all(type(state.get(k)) is int and state[k] >= minimum for k, minimum in
                        (("context", 1), ("max_tokens", 0), ("slots", 1))) and
                    isinstance(state.get("models"), dict) and
                    type(state["models"].get("data")) is list and
                    0 < len(state["models"]["data"]) <= 16 and
                    all(type(m) is dict and isinstance(m.get("id"), str) and
                        0 < len(m["id"]) <= 256 for m in state["models"]["data"]) and
                    all(type(epoch.get(k)) is int and epoch[k] >= 0 for k in
                        ("admitted", "completed", "failed", "rejected", "timed_out", "cancelled",
                         "engine_restarts")))
            else:
                provenance = False
            if not provenance:
                self.violation("missing_runtime_provenance")
            elif self.baseline is None:
                self.baseline = copy.deepcopy(value)
            elif (value["runtime_state"] != self.baseline["runtime_state"] or
                  value["activity_epoch"] != self.baseline["activity_epoch"]):
                self.violation("runtime_or_activity_changed")
            if self.grant is None or not self.grant.valid(now):
                self.violation("exclusive_grant_missing_invalid_or_expired")
            else:
                if _identity(value.get("controller_identity")) != self.grant.controller:
                    self.violation("controller_identity_changed")
                devices = value.get("devices")
                if (not isinstance(devices, list) or any(not isinstance(x, str) for x in devices)
                        or len(set(devices)) != len(devices)
                        or sorted(devices) != sorted(self.grant.devices)):
                    self.violation("device_inventory_changed")
            processes = value.get("gpu_processes")
            if not isinstance(processes, list):
                self.violation("unknown_gpu_process_inventory")
            else:
                for process in processes:
                    if not isinstance(process, dict):
                        self.violation("unknown_process_identity")
                        continue
                    identity = _identity(process.get("identity"))
                    if identity is None:
                        self.violation("unknown_process_identity")
                    if self.grant is None or not self.registry.authorizes(process.get("worker_root"), begin):
                        self.violation("foreign_gpu_attachment")
            events = value.get("events")
            if not isinstance(events, list):
                self.violation("missing_activity_events")
            else:
                for event in events:
                    # Any reported contention/coverage event invalidates this run.
                    kind = event.get("kind") if isinstance(event, dict) else None
                    if kind not in ("foreign_compute", "ownership_changed", "coverage_gap"):
                        kind = "unclassified"
                    self.violation("activity_event:" + kind)

    def sample(self, active=True):
        if not self.lock.acquire(blocking=False):
            # Publication is CPU-only and bounded. Return the previous immutable
            # snapshot rather than waiting on the collector or inventing a fault.
            if self.published is not None:
                row = copy.deepcopy(self.published)
                now = self.clock()
                if (active and not self.invalidated and not self.read_overrun and self.grant is not None
                        and self.grant.valid(now) and
                        0 <= now - row["observed_monotonic"] <= self.max_age):
                    return row
            return dict(ownership_verified=False, exclusive_gpu=False, activity_covered=False,
                        installed_idle=False, active=None, queued=None, foreign_compute=None,
                        coverage_latched=True, violations=1, monitor_generation=self.generation,
                        observed_monotonic=self.clock(), runtime_state={}, activity_epoch={})
        try:
            if self.read_overrun:
                self.violation("source_read_deadline")
            now = self.clock()
            if now < self.started or now - self.started >= self.max_lifetime:
                self.violation("monitor_lifetime_or_clock")
            if self.last_finished is None:
                if now - self.started > self.max_age:
                    self.violation("startup_coverage_gap")
            elif not 0 <= now - self.last_finished <= self.max_age:
                self.violation("stale_cached_observation")
            if self.grant is None or not self.grant.valid(now):
                self.violation("exclusive_grant_missing_invalid_or_expired")
            row = self.latest or {}
            qualified = (active and self.observations >= 2 and not self.failures and not self.invalidated)
            row = copy.deepcopy(dict(
                ownership_verified=qualified, exclusive_gpu=qualified,
                activity_covered=qualified, installed_idle=row.get("installed_idle", False),
                active=row.get("active"), queued=row.get("queued"),
                foreign_compute=False if qualified else None,
                coverage_latched=True, violations=len(self.failures),
                monitor_generation=self.generation,
                observed_monotonic=self.last_finished if self.last_finished is not None else self.started,
                runtime_state=row.get("runtime_state", {}), activity_epoch=row.get("activity_epoch", {}),
                coverage_kind="explicit exclusion plus independently qualified interval-evidence provider",
                observation_count=self.observations,
            ))
            self.published = copy.deepcopy(row)
            return row
        finally:
            self.lock.release()

    def summary(self):
        with self.lock:
            return dict(generation=self.generation, observations=self.observations,
                        violations=copy.deepcopy(self.failures), started_monotonic=self.started,
                        last_finished_monotonic=self.last_finished)


class BoundedMonitor:
    """One reader thread, cached nonblocking sampler, no retries or reset."""
    def __init__(self, source, grant, clock=time.monotonic, interval=.2, **bounds):
        if not 0 < interval <= .25:
            raise ValueError("bounded sampling interval required")
        self.source, self.interval = source, interval
        self.state = MonitorState(grant, clock=clock, **bounds)
        if interval + self.state.max_read > self.state.max_age:
            raise ValueError("read budget plus cadence exceeds freshness budget")
        self.stop_event, self.ready_event = threading.Event(), threading.Event()
        self.thread = None
        self.ever_started = False
        self.closed = False
        self.read_started = None

    def start(self):
        if self.ever_started or self.closed:
            raise ValueError("monitor generations cannot restart or reset")
        self.ever_started = True
        self.thread = threading.Thread(target=self._read, name="dory-resource-monitor", daemon=True)
        try:
            self.thread.start()
        except BaseException:
            self.state.violation("reader_start_failed")
            self.closed = True
            raise
        return self

    def _read(self):
        while not self.stop_event.is_set():
            begin = self.state.clock()
            self.read_started = begin
            try:
                row = self.source.read(timeout=self.state.max_read)
                self.read_started = None
                self.state.observe(row, call_started=begin)
            except BaseException as error:
                self.read_started = None
                self.state.violation("source_error:" + type(error).__name__)
                if not isinstance(error, Exception):
                    return
            with self.state.changed:
                self.state.changed.notify_all()
            if self.state.sample()["ownership_verified"]:
                self.ready_event.set()
            if self.state.clock() - self.state.started >= self.state.max_lifetime:
                self.state.violation("monitor_lifetime_or_clock")
                return
            self.stop_event.wait(self.interval)

    def sample(self):
        started = self.read_started
        if started is not None and self.state.clock() - started > self.state.max_read:
            self.state.read_overrun = True
        active = self.thread is not None and self.thread.is_alive() and not self.stop_event.is_set()
        return self.state.sample(active=active)

    def register_worker(self, identity):
        self.state.registry.register(identity)

    def release_worker(self, identity, verified):
        if verified is not True:
            self.state.violation("private_cleanup_unverified")
            return
        self.state.registry.release(identity)

    def fence(self, cutoff, deadline):
        """Bounded finalization barrier; ordinary sample() never waits for I/O."""
        expires = min(deadline, self.state.clock() + 1)
        with self.state.changed:
            while True:
                row = self.sample()
                if row["violations"] or not (self.thread and self.thread.is_alive()):
                    raise ValueError("monitor cannot fence failed/inactive coverage")
                coverage = self.state.coverage
                if (row["ownership_verified"] and self.state.last_finished >= cutoff
                        and coverage is not None and coverage["end"] >= cutoff):
                    return row
                remaining = expires - self.state.clock()
                if remaining <= 0:
                    self.state.violation("final_coverage_timeout")
                    raise TimeoutError("no complete observation through cleanup/restoration cutoff")
                self.state.changed.wait(min(.05, remaining))

    def stop(self, timeout=1):
        if not 0 < timeout <= 1:
            raise ValueError("bounded monitor shutdown required")
        self.stop_event.set()
        self.closed = True
        if self.thread is not None and self.thread.ident is not None:
            self.thread.join(timeout)
            if self.thread.is_alive():
                self.state.violation("reader_did_not_stop")
                raise RuntimeError("monitor reader exceeded shutdown bound")

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()


class ReadOnlyProbe:
    """Conservative Windows/API/process probe; no stop/reload/model changes.

    WDDM may list graphical contexts as compute attachments. They remain HOLD:
    no implicit graphics whitelist or inference from sampled zero utilization.
    No interval-event backend is claimed; callers may feed additional observed
    contention via MonitorState.violation. Unknown/denied inspection rejects.
    """
    def __init__(self, installation, controller, registry=None, clock=time.monotonic):
        if not controller.valid():
            raise ValueError("exact controller identity required")
        self.installation = Path(installation).resolve()
        self.controller, self.clock = controller, clock
        self.registry = registry if registry is not None else WorkerRegistry()

    def read(self, timeout):
        import psutil
        begin = self.clock()
        deadline = begin + timeout
        def remaining():
            value = deadline - self.clock()
            if value <= 0:
                raise TimeoutError("resource probe deadline")
            return value
        def identity(process):
            return dict(pid=process.pid, created=process.create_time(),
                        executable=str(Path(process.exe()).resolve()))
        def query(option):
            result = subprocess.run(["nvidia-smi", option, "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, timeout=remaining())
            if result.returncode != 0:
                raise ValueError("GPU query failed")
            if len(result.stdout) > 65536:
                raise ValueError("GPU response exceeds probe limit")
            return result.stdout.splitlines()
        if identity(psutil.Process(self.controller.pid)) != self.controller.__dict__:
            raise ValueError("controller identity changed")
        devices = [x.strip() for x in query("--query-gpu=uuid") if x.strip()]
        if not devices:
            raise ValueError("GPU inventory unknown")
        # PID-only output avoids process-name CSV quoting ambiguity.
        gpu_pids = {int(x.strip()) for x in query("--query-compute-apps=pid") if x.strip()}
        gpu_processes = []
        for pid in sorted(gpu_pids):
            process = psutil.Process(pid)
            ancestors = [process, *process.parents()]
            owner = None
            for ancestor in ancestors:
                if self.registry.authorizes(identity(ancestor), begin):
                    owner = identity(ancestor)
                    break
            gpu_processes.append(dict(identity=identity(process), worker_root=owner))
            remaining()
        listeners = {c.pid for c in psutil.net_connections(kind="tcp")
                     if c.status == psutil.CONN_LISTEN and c.laddr.port == 8001}
        remaining()
        state = dict(running=False, absence=dict(port=8001, listeners=0, scope="all_local_interfaces"))
        epoch, active, queued, healthy = dict(running=False, absence_generation="snapshot-only"), 0, 0, True
        if listeners:
            if len(listeners) != 1 or None in listeners:
                raise ValueError("ambiguous API ownership")
            owner = psutil.Process(listeners.pop())
            command = owner.cmdline()
            entries = [Path(arg).resolve() for arg in command if str(arg).lower().startswith(
                       str(self.installation).lower() + "\\")]
            if not entries:
                raise ValueError("foreign API ownership")
            key = owner.environ().get("COLI_API_KEY")
            if "--api-key" in command:
                key = command[command.index("--api-key") + 1]
            def request(path):
                headers = {"Authorization": "Bearer " + key} if key else {}
                req = urllib.request.Request("http://127.0.0.1:8001" + path, headers=headers)
                with urllib.request.urlopen(req, timeout=remaining()) as response:
                    data = response.read(65537)
                    if len(data) > 65536:
                        raise ValueError("API response exceeds probe limit")
                    return json.loads(data)
            health = request("/health")
            model = request("/v1/models")
            scheduler = health["scheduler"]
            active, queued = scheduler["active"], scheduler["queued"]
            healthy = health["status"] == "ok"
            state = dict(running=True, owner=identity(owner), entrypoints=list(map(str, entries)),
                         models=model, context=health.get("context_tokens"),
                         max_tokens=health.get("max_tokens"), slots=health.get("kv_slots"))
            epoch = {k: scheduler[k] for k in
                     ("admitted", "completed", "failed", "rejected", "timed_out", "cancelled")}
            epoch.update(engine_restarts=health.get("engine_restarts"), owner=identity(owner))
        remaining()
        return dict(started_monotonic=begin, finished_monotonic=self.clock(),
                    query_ok=True, ownership_verified=True, installed_idle=healthy,
                    active=active, queued=queued, runtime_state=state, activity_epoch=epoch,
                    devices=devices, gpu_processes=gpu_processes, events=[],
                    controller_identity=copy.deepcopy(self.controller.__dict__),
                    coverage=dict(complete=False, reason="snapshot-only WDDM probe; interval coverage unqualified"))
