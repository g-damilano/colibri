"""Explicit desktop-tolerant correctness diagnostic; never strict admission/timing."""

import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

try:
    from . import dory_nr4_g1_runner as runner
    from . import dory_nr4_g1_process as process
    from .dory_boundary_controller import terminate_job
except ImportError:
    import dory_nr4_g1_runner as runner
    import dory_nr4_g1_process as process
    from dory_boundary_controller import terminate_job


CASES = ("NR4-G1-009", "NR4-G1-098", "NR4-G1-028", "NR4-G1-100")
UUID = "e3bed67bbc9d6ec037abb5378f81681a"
SWITCH = "--desktop-correctness-screen"


class Budget:
    """Single-use reservation; failed attempts count; no reset or retry."""
    def __init__(self, clock=time.monotonic):
        self.clock, self.deadline = clock, clock() + 180
        self.starts, self.failed = 0, False

    def reserve(self):
        runner.require(not self.failed and self.clock() < self.deadline, "screen expired/invalid")
        runner.require(self.starts < 8, "screen eight-start limit")
        self.starts += 1


def commands(corpus, manifest, identity, directory):
    runner.require(identity["kind"] == "cuda_fixture_worker" and identity["device"] == 0,
                   "desktop diagnostic device/kind")
    runner.require(identity.get("desktop_screen_uuid") == UUID, "diagnostic UUID")
    result = []
    for index, key in enumerate(CASES):
        case = next(c for c in manifest["cases"] if c["id"] == key)
        runner.require(case["expected_dispatch"] is not None and case["output_bytes"] <= 180,
                       "diagnostic output scope")
        modes = ("reference", "candidate") if index % 2 == 0 else ("candidate", "reference")
        for mode in modes:
            output = Path(directory).resolve() / f"{len(result):02d}" / "output.f32"
            command = [str(Path(identity[mode]["path"]).resolve()), SWITCH, UUID, "--case",
                       *[str(case[k]) for k in ("format", "width", "outputs", "rows",
                                               "row_words", "shared_cap")], "0",
                       str((Path(corpus) / case["files"]["weights.u32le"]["path"]).resolve()),
                       str((Path(corpus) / case["files"]["activations.f32le"]["path"]).resolve()),
                       str(output)]
            result.append((case, mode, command, output))
    return result


def invoke(command, output, expected_bytes, budget):
    try:
        try:
            return _invoke(command, output, expected_bytes, budget)
        finally:
            # Job accounting may reach zero just before inherited file handles
            # finish closing. Verify our files are released, even on failure.
            files_released([output.parent / "stdout.private",
                            output.parent / "stderr.private", output])
    except BaseException:
        budget.failed = True
        raise


def files_released(paths):
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                  ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    deadline = time.monotonic() + 1
    for path in paths:
        if not path.exists():
            continue
        while True:
            handle = kernel.CreateFileW(str(path), 0x80000000, 0, None, 3, 0x80, None)
            if handle != ctypes.c_void_p(-1).value:
                runner.require(bool(kernel.CloseHandle(handle)), "screen file handle close")
                break
            if time.monotonic() >= deadline:
                raise runner.GateError("screen files still held after cleanup")
            time.sleep(.01)


def _invoke(command, output, expected_bytes, budget):
    """Bootstrap waits for private Job assignment before native target starts."""
    budget.reserve()
    root = output.parent
    root.mkdir()
    nonce = secrets.token_hex(32)
    config = root / "request.private.json"
    config.write_text(json.dumps(dict(command=command, nonce=nonce,
                                     binary_sha256=runner.digest(command[0]))))
    out, err = root / "stdout.private", root / "stderr.private"
    child = job = None
    clean = False
    with out.open("xb") as stdout, err.open("xb") as stderr:
        try:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                      "--child", str(config)], stdin=subprocess.PIPE,
                                     stdout=stdout, stderr=stderr, cwd=root,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
            job = process.assign_job(child.pid)
            runner.require(job is not None, "screen Job assignment")
            child.stdin.write((nonce + "\n").encode())
            child.stdin.close()
            deadline = min(budget.deadline, time.monotonic() + 20)
            while True:
                runner.require(out.stat().st_size <= 65536 and err.stat().st_size <= 65536,
                               "screen log bound")
                runner.require(not output.exists() or output.stat().st_size <= expected_bytes,
                               "screen output bound")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("desktop diagnostic deadline")
                try:
                    code = child.wait(timeout=min(.025, remaining))
                    break
                except subprocess.TimeoutExpired:
                    pass
            drain = time.monotonic() + .5
            while process.job_active(job) and time.monotonic() < drain:
                time.sleep(.01)
            runner.require(process.job_active(job) == 0, "screen descendants remain")
            runner.require(code == 0, "screen worker exit")
        except BaseException:
            budget.failed = True
            raise
        finally:
            try:
                if job is not None:
                    terminate_job(job)
                    clean = True
            finally:
                if child is not None:
                    if child.poll() is None:
                        child.kill()
                    child.wait(timeout=10)
                    if child.stdin and not child.stdin.closed:
                        child.stdin.close()
    runner.require(clean and out.stat().st_size <= 65536 and err.stat().st_size == 0,
                   "screen cleanup/logs")
    runner.require(output.is_file() and output.stat().st_size == expected_bytes,
                   "screen complete output")
    return json.loads(out.read_text()), output.read_bytes()


def run(corpus, identity, directory, *, authorized=False):
    runner.require(authorized is True, "explicit desktop-correctness authorization required")
    runner.require(sys.platform == "win32", "Windows diagnostic only")
    runner.check_identity(identity)
    manifest = runner.verified_corpus(corpus, identity)
    directory = Path(directory).resolve()
    calls = commands(corpus, manifest, identity, directory)
    directory.mkdir(exist_ok=False)
    budget, buffers = Budget(), {}
    receipt = dict(passed=False, scope="user-authorized desktop-tolerant correctness screen only",
                   policy="Windows rendering allowed; no exclusive interval claim",
                   authorization="Explicit user selection: Authorize correctness screen",
                   strict_admission_qualified=False, complete_device_G1=False,
                   performance_qualified=False, promotion=False, starts=0, calls=[], pairs=[])
    try:
        for case, mode, command, output in calls:
            runner.check_identity(identity)
            runner.check_inputs(corpus, case)
            raw, data = invoke(command, output, case["output_bytes"], budget)
            runner.check_identity(identity)
            runner.check_inputs(corpus, case)
            process.normalize(case, mode, identity, raw, data, 0, True)
            receipt["calls"].append(dict(case_id=case["id"], mode=mode,
                                        worker_sha256=identity[mode]["sha256"], native=raw,
                                        output_sha256=runner.digest(output),
                                        input_sha256={k: v["sha256"] for k, v in case["files"].items()}))
            buffers[(case["id"], mode)] = data
            if all((case["id"], m) in buffers for m in ("reference", "candidate")):
                comparison = runner.compare_buffers(buffers[(case["id"], "reference")],
                                                    buffers[(case["id"], "candidate")],
                                                    case["output_bytes"])
                receipt["pairs"].append(dict(case_id=case["id"], **comparison))
            receipt["starts"] = budget.starts
            (directory / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
        runner.require(budget.clock() < budget.deadline and budget.starts == 8 and
                       len(receipt["pairs"]) == 4, "screen coverage/deadline")
        receipt["passed"] = True
    except BaseException as error:
        budget.failed = True
        receipt["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        receipt["starts"] = budget.starts
        (directory / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def bootstrap(path):
    config = json.loads(Path(path).read_text())
    command = config["command"]
    runner.require(sys.stdin.buffer.readline().decode().strip() == config["nonce"], "start fence")
    runner.require(len(command) == 14 and command[1:4] == [SWITCH, UUID, "--case"] and
                   Path(command[0]).suffix == ".exe" and
                   runner.digest(command[0]) == config["binary_sha256"], "diagnostic command identity")
    return subprocess.run(command, stdin=subprocess.DEVNULL,
                          creationflags=subprocess.CREATE_NO_WINDOW).returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", type=Path)
    args = parser.parse_args()
    runner.require(args.child is not None, "screen requires explicit parent API authorization")
    raise SystemExit(bootstrap(args.child))
