"""CPU-only admission integration. Neither synthetic monitors nor plans admit CUDA."""

import copy
import hashlib
import json
from pathlib import Path
import time

try:
    from . import dory_nr4_g1_runner as runner
    from .dory_boundary_controller import require_idle
except ImportError:
    import dory_nr4_g1_runner as runner
    from dory_boundary_controller import require_idle


def native_plan(corpus, identity, destination, *, screen=False):
    """Read-only native command preparation; not a process launcher or grant."""
    runner.require(identity["kind"] == "cuda_fixture_worker", "native plan identity kind")
    runner.check_identity(identity)
    manifest = runner.verified_corpus(corpus, identity)
    selected = manifest["cases"]
    if screen:
        keys = ((113, 512, 2), (114, 4096, 3), (113, 2560, 5), (114, 4096, 5))
        selected = [next(c for c in manifest["cases"]
                         if (c["format"], c["width"], c["rows"]) == key) for key in keys]
    calls = []
    for case in selected:
        for mode in ("reference", "candidate"):
            out = Path(destination).resolve() / f"{len(calls):03d}" / "output.f32"
            argv = [str(Path(identity[mode]["path"]).resolve()), "--case",
                    *[str(case[k]) for k in ("format", "width", "outputs", "rows", "row_words", "shared_cap")],
                    str(identity["device"]),
                    str((Path(corpus) / case["files"]["weights.u32le"]["path"]).resolve()),
                    str((Path(corpus) / case["files"]["activations.f32le"]["path"]).resolve()), str(out)]
            calls.append(dict(case_id=case["id"], mode=mode, argv=argv,
                              artifact_sha256=identity[mode]["sha256"],
                              expected_dispatch=case["expected_dispatch"]))
    return dict(scope="CPU file-only native command plan, NOT admission", gpu_execution="HOLD",
                gpu_runs=0, stage="falsification_screen_not_complete_G1" if screen else "full_fixture_scope",
                starts=len(calls), max_starts_per_generation=8,
                minimum_generations=(len(calls) + 7) // 8,
                automatic_restart_or_rebaseline=False, calls=calls)


class CpuAdmissionSession:
    """Exercise the existing monitor/owner protocol, never physical qualification."""
    def __init__(self, monitor, identity, *, clock=time.monotonic, lifetime=30):
        if identity["kind"] != "cpu_protocol_standin":
            runner.admit_gpu(identity)
        runner.require(0 < lifetime <= 60, "CPU admission lifetime")
        self.monitor, self.clock = monitor, clock
        self.deadline = clock() + lifetime
        self.failed, self.finished, self.baseline = None, False, None
        self.active, self.starts = None, 0
        self.reserved = False
        self.identity = copy.deepcopy(identity)
        self.seal = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def invalidate(self, error):
        if self.failed is None:
            self.failed = f"{type(error).__name__}: {error}"

    def bind(self, identity):
        try:
            runner.require(hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() ==
                           self.seal, "admission request identity changed")
        except BaseException as error:
            self.invalidate(error)
            raise

    def checkpoint(self):
        try:
            runner.require(not self.finished and self.failed is None, "admission generation closed/invalid")
            runner.require(self.clock() < self.deadline, "admission deadline")
            runner.check_identity(self.identity)
            row = self.monitor.sample()
            require_idle(row, self.baseline, now=self.clock())
            if self.baseline is None:
                self.baseline = copy.deepcopy(row)
            return row
        except BaseException as error:
            self.invalidate(error)
            raise

    def reserve_worker(self):
        try:
            self.checkpoint()
            runner.require(self.active is None and not self.reserved and self.starts < 8,
                           "admission worker/start cap")
            self.starts += 1
            self.reserved = True  # Count attempts before Popen, including failed starts.
        except BaseException as error:
            self.invalidate(error)
            raise

    def register_worker(self, identity):
        try:
            self.checkpoint()
            runner.require(self.reserved and self.active is None, "admission start not reserved")
            # Track attempted registration for cleanup even if the monitor fails.
            self.active = copy.deepcopy(identity)
            self.reserved = False
            self.monitor.register_worker(identity)
            self.checkpoint()
        except BaseException as error:
            self.invalidate(error)
            raise

    def release_worker(self, identity, verified):
        # Cleanup must run even after revocation/expiry/checkpoint failure.
        try:
            if self.active is None and self.failed is not None:
                return  # Registration failed before any root was installed.
            runner.require(self.active == identity, "admission cleanup root identity")
            self.monitor.release_worker(identity, verified)
            runner.require(verified is True, "admission cleanup unverified")
            self.active = None
        except BaseException as error:
            self.invalidate(error)
            raise

    def finalize(self):
        try:
            runner.require(self.active is None and not self.reserved, "admission finalization before cleanup")
            self.checkpoint()
            cutoff = self.clock()  # Only after all process cleanup/retirement.
            self.monitor.finalize_coverage(cutoff, self.deadline)
            self.checkpoint()
            self.finished = True
            return dict(passed=True, scope="CPU simulated admission protocol only", gpu_runs=0,
                        device_correctness="UNQUALIFIED", cleanup_cutoff=cutoff,
                        starts=self.starts, identity_seal=self.seal)
        except BaseException as error:
            self.invalidate(error)
            raise
