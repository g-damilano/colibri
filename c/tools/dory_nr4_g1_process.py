"""Fresh-process NR4 adapter. CUDA identities still hit unconditional GPU HOLD."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
from ctypes import wintypes

try:
    from . import dory_nr4_g1_runner as runner
except ImportError:
    import dory_nr4_g1_runner as runner


def job_active(job):
    class Accounting(ctypes.Structure):
        _fields_ = [(n, ctypes.c_longlong) for n in ("user", "kernel", "period_user", "period_kernel")] + [
            (n, wintypes.DWORD) for n in ("faults", "total", "active", "terminated")]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
    account = Accounting()
    runner.require(bool(kernel.QueryInformationJobObject(
        job, 1, ctypes.byref(account), ctypes.sizeof(account), None)), "job accounting failed")
    return account.active


def assign_job(pid):
    """Private kill-on-close Job with explicit 64-bit HANDLE signatures."""
    class Basic(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
                    ("flags", wintypes.DWORD), ("min_ws", ctypes.c_size_t),
                    ("max_ws", ctypes.c_size_t), ("active", wintypes.DWORD),
                    ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
                    ("scheduling", wintypes.DWORD)]
    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_ulonglong * 6),
                    ("process_mem", ctypes.c_size_t), ("job_mem", ctypes.c_size_t),
                    ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes, kernel.CreateJobObjectW.restype = [
        ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE
    kernel.OpenProcess.argtypes, kernel.OpenProcess.restype = [
        wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    runner.require(bool(job), "private job create failed")
    handle = None
    try:
        info = Extended()
        info.basic.flags = 0x2000
        runner.require(bool(kernel.SetInformationJobObject(job, 9, ctypes.byref(info),
                                                         ctypes.sizeof(info))), "private job limits")
        handle = kernel.OpenProcess(0x0100 | 0x0001, False, pid)
        runner.require(bool(handle) and bool(kernel.AssignProcessToJobObject(job, handle)),
                       "private job assignment failed")
    except BaseException:
        kernel.CloseHandle(job)
        raise
    finally:
        if handle:
            kernel.CloseHandle(handle)
    return job


def normalize(case, mode, identity, raw, output, exit_code, cleanup_verified):
    """Wrap parent-bound identity; do not label it independently traced dispatch."""
    expected = case["expected_dispatch"]
    response = dict(raw, schema=1, case_id=case["id"], mode=mode,
                    worker_sha256=identity[mode]["sha256"],
                    input_sha256={k: v["sha256"] for k, v in case["files"].items()},
                    requested_cap=case["shared_cap"], exit_code=exit_code, output=output,
                    cleanup_verified=cleanup_verified, identity_scope="parent-bound input/artifact hashes")
    if expected is None:
        # The native rejection record has no macro/device fields.
        response["macro"] = identity[mode]["macro"]
    else:
        # All dynamic launch fields below MUST come from the native record.
        runner.require(raw.get("requested_cap") == case["shared_cap"], "native requested cap")
        nr = raw["runtime_nr"]
        runner.require(type(nr) is int and 1 <= nr <= 4, "native runtime rows")
        response["dispatch"] = dict(runtime_nr=raw["runtime_nr"], template_nr=raw["template_nr"],
                                    dynamic_shared_bytes=raw["shared"],
                                    live_rows=[min(nr, case["rows"] - s)
                                               for s in range(0, case["rows"], nr)])
        response["device"] = raw.get("device", identity["device"])
    runner.validate_response(case, mode, response, identity)
    return response


class ProcessAdapter:
    def __init__(self, directory, *, cpu_test=False, timeout=10., log_limit=65536, checkpoint=None):
        runner.require(0 < timeout <= 60 and 0 < log_limit <= 1048576, "unbounded process budget")
        self.directory = Path(directory).resolve()
        self.directory.mkdir(exist_ok=False)
        self.cpu_test, self.timeout, self.log_limit = cpu_test, timeout, log_limit
        self.index = 0
        self.checkpoint = checkpoint

    def __call__(self, corpus, case, mode, identity):
        try:
            return self._run(corpus, case, mode, identity)
        except BaseException as error:
            if self.checkpoint is not None:
                self.checkpoint.invalidate(error)
            raise

    def _run(self, corpus, case, mode, identity):
        # Before process creation, imports of containment machinery, or file writes.
        if not (self.cpu_test and identity["kind"] == "cpu_protocol_standin"):
            runner.admit_gpu(identity)
        runner.check_identity(identity)
        if self.checkpoint is not None:
            self.checkpoint.bind(identity)
            self.checkpoint.checkpoint()
        runner.require(sys.platform == "win32", "Windows job containment required")
        runner.check_inputs(corpus, case)
        row = identity[mode]
        runner.require(Path(row["path"]).suffix == ".py", "CPU stand-in must be a script")
        interpreter = identity["interpreter"]
        runner.require(Path(interpreter["path"]).resolve() == Path(sys.executable).resolve() and
                       runner.digest(interpreter["path"]) == interpreter["sha256"],
                       "CPU interpreter identity")
        runner.require(identity["adapter_sha256"] == runner.digest(__file__), "adapter source identity")
        try:
            from .dory_boundary_controller import terminate_job
        except ImportError:
            from dory_boundary_controller import terminate_job
        self.index += 1
        root = self.directory / str(self.index)
        root.mkdir()
        output = root / "output.f32"
        command = [str(Path(interpreter["path"]).resolve()), str(Path(row["path"]).resolve()),
                   "--case", str(case["format"]),
                   str(case["width"]), str(case["outputs"]), str(case["rows"]),
                   str(case["row_words"]), str(case["shared_cap"]), str(identity["device"]),
                   str((Path(corpus) / case["files"]["weights.u32le"]["path"]).resolve()),
                   str((Path(corpus) / case["files"]["activations.f32le"]["path"]).resolve()), str(output)]
        # Bootstrap does not execute target code until Job assignment completes.
        nonce = secrets.token_hex(32)
        request = root / "request.private.json"
        request.write_text(json.dumps(dict(command=command, nonce=nonce)), encoding="utf-8")
        stdout_path, stderr_path = root / "stdout.private", root / "stderr.private"
        process = job = registered = None
        cleanup_ok, orphaned, code = False, False, None
        with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
            try:
                if self.checkpoint is not None:
                    self.checkpoint.reserve_worker()
                process = subprocess.Popen(
                    [interpreter["path"], str(Path(__file__).resolve()), "--child", str(request)],
                    stdin=subprocess.PIPE, stdout=stdout, stderr=stderr,
                    creationflags=subprocess.CREATE_NO_WINDOW, cwd=root)
                job = assign_job(process.pid)
                runner.require(job is not None, "private job assignment failed")
                runner.check_identity(identity)
                if self.checkpoint is not None:
                    import psutil
                    owned = psutil.Process(process.pid)
                    registered = dict(pid=owned.pid, created=owned.create_time(),
                                      executable=str(Path(owned.exe()).resolve()))
                    self.checkpoint.register_worker(registered)
                    self.checkpoint.checkpoint()
                process.stdin.write((nonce + "\n").encode())
                process.stdin.close()
                deadline = time.monotonic() + self.timeout
                while True:
                    if self.checkpoint is not None:
                        self.checkpoint.checkpoint()
                    runner.require(stdout_path.stat().st_size <= self.log_limit and
                                   stderr_path.stat().st_size <= self.log_limit, "worker log limit")
                    runner.require(not output.exists() or output.stat().st_size <= case["output_bytes"],
                                   "worker output limit")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("worker timeout")
                    try:
                        code = process.wait(timeout=min(.025, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
                # Windows Job exit accounting can trail the process-handle
                # signal. Allow a bounded drain, never infer cleanup from wait.
                drain_deadline = time.monotonic() + .5
                while job_active(job) != 0 and time.monotonic() < drain_deadline:
                    time.sleep(.01)
                orphaned = job_active(job) != 0
            finally:
                try:
                    if job is not None:
                        terminate_job(job)  # Checks zero active members and closes handle.
                        cleanup_ok = True
                finally:
                    process_cleanup_ok = False
                    try:
                        if process is not None:
                            if process.poll() is None:
                                process.kill()
                            process.wait(timeout=10)
                            if process.stdin and not process.stdin.closed:
                                process.stdin.close()
                            process_cleanup_ok = True
                    finally:
                        if self.checkpoint is not None and registered is not None:
                            self.checkpoint.release_worker(
                                registered, cleanup_ok and process_cleanup_ok and
                                (code is None or not orphaned))
        runner.require(cleanup_ok and not orphaned, "worker descendants/cleanup failed")
        runner.require(code == 0, "worker exit/cleanup status")
        runner.require(stdout_path.stat().st_size <= self.log_limit and
                       stderr_path.stat().st_size == 0, "worker logs invalid")
        runner.check_identity(identity)
        runner.check_inputs(corpus, case)
        if self.checkpoint is not None:
            self.checkpoint.checkpoint()
        raw = json.loads(stdout_path.read_text(encoding="utf-8"))
        runner.require(isinstance(raw, dict), "worker JSON object required")
        if case["expected_dispatch"] is None:
            runner.require(not output.exists(), "rejected worker wrote output")
            data = b""
        else:
            runner.require(output.is_file() and output.stat().st_size == case["output_bytes"],
                           "worker output size")
            data = output.read_bytes()
        return normalize(case, mode, identity, raw, data, code, cleanup_ok)


def child(request):
    config = json.loads(Path(request).read_text())
    # Private bootstrap only; nonce is a start fence, NOT a GPU authority grant.
    if sys.stdin.buffer.readline().decode().strip() != config["nonce"]:
        return 3
    # This bootstrap is CPU preparation only, not a general native launcher.
    command = config["command"]
    if config.get("operation") == "offline_disassembler":
        try:
            from .dory_nr4_g1_linked import trusted_tools
        except ImportError:
            from dory_nr4_g1_linked import trusted_tools
        if (Path(command[0]).name != "cuobjdump.exe" or
                runner.digest(command[0]) != trusted_tools()["cuobjdump.exe"] or
                command[1] not in ("--dump-sass", "--dump-resource-usage")):
            return 3
    elif Path(command[0]).resolve() != Path(sys.executable).resolve() or Path(command[1]).suffix != ".py":
        return 3
    env = dict(os.environ, COLI_CUDA_BD_FLOAT_STATIC="1", COLI_CUDA_BD_FLOAT_PACKED="1",
               COLI_CUDA_BD_FLOAT_PACKED_DECODE="1")
    return subprocess.run(config["command"], stdin=subprocess.DEVNULL, env=env,
                          creationflags=subprocess.CREATE_NO_WINDOW).returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(child(args.child))
