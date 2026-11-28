"""Offline PE and linked CUDA-code identity checks; never executes the worker."""

import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
import secrets

try:
    from . import dory_nr4_g1_runner as runner
    from . import dory_packed_compiler_audit as audit
except ImportError:
    import dory_nr4_g1_runner as runner
    import dory_packed_compiler_audit as audit


def pe_executable(path):
    data = Path(path).read_bytes()
    runner.require(len(data) >= 64 and data[:2] == b"MZ", "not a PE executable")
    at, = struct.unpack_from("<I", data, 60)
    runner.require(64 <= at <= len(data) - 24 and data[at:at + 4] == b"PE\0\0", "PE header")
    machine, sections = struct.unpack_from("<HH", data, at + 4)
    size, flags = struct.unpack_from("<HH", data, at + 20)
    runner.require(machine == 0x8664 and 0 < sections <= 96, "PE AMD64 sections")
    runner.require(flags & 2 and not flags & 0x2000, "PE must be executable, not DLL")
    optional = at + 24
    runner.require(size >= 112 and optional + size + sections * 40 <= len(data), "PE optional/section bounds")
    magic, = struct.unpack_from("<H", data, optional)
    entry, = struct.unpack_from("<I", data, optional + 16)
    image, = struct.unpack_from("<I", data, optional + 56)
    runner.require(magic == 0x20B and 0 < entry < image, "PE64 entry point")
    entry_backed = False
    for i in range(sections):
        section = optional + size + i * 40
        virtual_size, address, raw_size, raw_at = struct.unpack_from("<IIII", data, section + 8)
        characteristics, = struct.unpack_from("<I", data, section + 36)
        runner.require(raw_at + raw_size <= len(data), "PE section raw bounds")
        if address <= entry < address + min(virtual_size, raw_size) and characteristics & 0x20000000:
            entry_backed = True
    runner.require(entry_backed, "PE entry not backed by executable section")
    return dict(machine="AMD64", kind="PE32+ executable", entry_rva=entry,
                sha256=hashlib.sha256(data).hexdigest())


def check_dumps(sass, resources, expected):
    runner.require(set(re.findall(r"^arch = (\S+)\s*$", sass, re.MULTILINE)) == {"sm_120"},
                   "linked target architecture")
    result = []
    for row in expected:
        name = audit.symbol(row["nr"], row["format"])
        copies = audit.sass_functions(sass, name)
        hashes = [audit.encoding_hash(audit.instructions(text)) for text in copies]
        runner.require(all(h == row["encoding_sha256"] for h in hashes), "linked kernel encoding mismatch")
        matches = re.findall(r"Function " + re.escape(name) +
                             r":\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", resources)
        want = tuple(str(row[k]) for k in ("registers", "stack_bytes", "static_shared_bytes", "local_bytes"))
        runner.require(len(matches) == len(copies) and all(m == want for m in matches),
                       "linked kernel resources/coverage mismatch")
        result.append(dict(nr=row["nr"], format=row["format"], copies=len(copies),
                           encoding_sha256=hashes[0], registers=row["registers"]))
    return result


def trusted_tools():
    root = Path(__file__).resolve().parents[2]
    return json.loads((root / "docs/experiments/dory-native/packed-compiler-g0.json").read_text())["tools"]["tools"]


def offline_dump(command, directory, environment, limit=8 * 1024 * 1024):
    """File-backed output, owned Job containment; sampled limits, not disk quotas."""
    try:
        from . import dory_nr4_g1_process as process
        from .dory_boundary_controller import terminate_job
    except ImportError:
        import dory_nr4_g1_process as process
        from dory_boundary_controller import terminate_job
    runner.require(sys.platform == "win32", "offline Job containment requires Windows")
    directory = Path(directory).resolve()
    directory.mkdir()
    nonce = secrets.token_hex(32)
    request = directory / "request.private.json"
    request.write_text(json.dumps(dict(command=command, nonce=nonce, operation="offline_disassembler")))
    out, err = directory / "stdout.private", directory / "stderr.private"
    child = job = None
    clean = False
    with out.open("xb") as stdout, err.open("xb") as stderr:
        try:
            child = subprocess.Popen([sys.executable, str(Path(process.__file__).resolve()),
                                      "--child", str(request)], stdin=subprocess.PIPE,
                                     stdout=stdout, stderr=stderr, env=environment,
                                     cwd=directory, creationflags=subprocess.CREATE_NO_WINDOW)
            job = process.assign_job(child.pid)
            runner.require(job is not None, "offline job assignment")
            child.stdin.write((nonce + "\n").encode())
            child.stdin.close()
            deadline = time.monotonic() + 60
            while True:
                runner.require(out.stat().st_size <= limit and err.stat().st_size <= 65536,
                               "offline output limit")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("offline extraction deadline")
                try:
                    code = child.wait(timeout=min(.025, remaining))
                    break
                except subprocess.TimeoutExpired:
                    pass
            drain = time.monotonic() + .5
            while process.job_active(job) and time.monotonic() < drain:
                time.sleep(.01)
            runner.require(process.job_active(job) == 0, "offline descendants remain")
            runner.require(code == 0, "offline tool exit")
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
    runner.require(clean and out.stat().st_size <= limit and err.stat().st_size == 0,
                   "offline cleanup/output failure")
    return out.read_bytes()


def inspect_linked(binary, tool, nvdisasm, mode, destination):
    """Run read-only cuobjdump, NOT binary. No ownership grant is created."""
    runner.require(mode in (0, 1), "linked mode")
    pe = pe_executable(binary)
    tool_sha = runner.digest(tool)
    nv_sha = runner.digest(nvdisasm)
    trusted = trusted_tools()
    runner.require(Path(tool).name == "cuobjdump.exe" and Path(nvdisasm).name == "nvdisasm.exe" and
                   tool_sha == trusted["cuobjdump.exe"] and nv_sha == trusted["nvdisasm.exe"],
                   "unqualified offline tool identity")
    root = Path(__file__).resolve().parents[2]
    evidence = root / "docs/experiments/dory-native/nr4-float-code-cache-compile-g0.json"
    g0 = json.loads(evidence.read_text())
    expected = g0["comparison"]["modes"][mode]["functions"]
    destination = Path(destination).resolve()
    destination.mkdir(exist_ok=False)
    # Isolate helper resolution: executable directory, current directory and
    # PATH contain only checksum-verified CUDA tools plus Windows System32.
    cage = destination / "tools"
    cage.mkdir()
    for name, source in (("cuobjdump.exe", tool), ("nvdisasm.exe", nvdisasm)):
        (cage / name).write_bytes(Path(source).read_bytes())
        runner.require(runner.digest(cage / name) == trusted[name], "offline tool copy identity")
    environment = dict(os.environ, PATH=str(cage) + os.pathsep +
                       str(Path(os.environ["SystemRoot"]) / "System32"))
    text = {}
    names = ",".join(audit.symbol(n, f) for n in (1, 4) for f in (113, 114))
    for kind, flag in (("sass", "--dump-sass"), ("resources", "--dump-resource-usage")):
        data = offline_dump([str(cage / "cuobjdump.exe"), flag, "--function", names,
                             str(Path(binary).resolve())], destination / f"{kind}-process", environment)
        (destination / f"{kind}.txt").write_bytes(data)
        text[kind] = data.decode("utf-8")
    functions = check_dumps(text["sass"], text["resources"], expected)
    runner.require(runner.digest(binary) == pe["sha256"] and runner.digest(tool) == tool_sha and
                   runner.digest(nvdisasm) == nv_sha,
                   "artifact changed during offline extraction")
    receipt = dict(schema=1, passed=True, scope="offline linked-code comparison only",
                   binary_sha256=pe["sha256"], tool_sha256=tool_sha, nvdisasm_sha256=nv_sha,
                   macro=mode, pe=pe,
                   functions=functions, gpu_runs=0, gpu_execution="HOLD",
                   baseline_lf_sha256=hashlib.sha256(evidence.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                   dumps={k: runner.digest(destination / f"{k}.txt") for k in text})
    (destination / "linked.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def check_linked_identity(row):
    """Receipt integrity ONLY, not independent PE-to-dump provenance/admission."""
    runner.require("linked_receipt" in row, "missing linked worker receipt")
    spec = row["linked_receipt"]
    path = Path(spec["path"])
    runner.require(runner.digest(path) == spec["sha256"], "linked receipt changed")
    receipt = json.loads(path.read_text())
    trusted = trusted_tools()
    runner.require(receipt["tool_sha256"] == trusted["cuobjdump.exe"] and
                   receipt["nvdisasm_sha256"] == trusted["nvdisasm.exe"], "linked tool identity")
    pe = pe_executable(row["path"])
    runner.require(receipt["schema"] == 1 and receipt["passed"] is True and
                   receipt["macro"] == row["macro"] and receipt["binary_sha256"] == row["sha256"] ==
                   pe["sha256"] and receipt["gpu_runs"] == 0 and receipt["gpu_execution"] == "HOLD",
                   "linked receipt artifact/mode/scope mismatch")
    root = Path(__file__).resolve().parents[2]
    baseline = root / "docs/experiments/dory-native/nr4-float-code-cache-compile-g0.json"
    runner.require(hashlib.sha256(baseline.read_bytes().replace(b"\r\n", b"\n")).hexdigest() ==
                   receipt["baseline_lf_sha256"], "linked baseline identity")
    text = {}
    for kind in ("sass", "resources"):
        dump = path.parent / f"{kind}.txt"
        runner.require(runner.digest(dump) == receipt["dumps"][kind], "linked dump changed")
        text[kind] = dump.read_text()
    expected = json.loads(baseline.read_text())["comparison"]["modes"][row["macro"]]["functions"]
    functions = check_dumps(text["sass"], text["resources"], expected)
    runner.require(functions == receipt["functions"], "linked function receipt mismatch")
    return receipt


def recheck_linked_identity(row, tool, nvdisasm, destination):
    """Independent read-only re-extraction boundary; still no execution grant."""
    prior = check_linked_identity(row)
    fresh = inspect_linked(row["path"], tool, nvdisasm, row["macro"], destination)
    runner.require(fresh["binary_sha256"] == prior["binary_sha256"] and
                   fresh["functions"] == prior["functions"], "linked re-extraction mismatch")
    return fresh
