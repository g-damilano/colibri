"""Offline cubin preparation for the approved desktop-coexistence G2 proposal.

No GPU admission, native benchmark launch or changes to earlier helpers.
"""

import json
import hashlib
import os
import re
from pathlib import Path
import secrets
import subprocess
import sys
import time

try:
    from . import dory_nr4_g1_linked as linked
    from . import dory_nr4_g1_process as process
    from . import dory_nr4_g1_runner as runner
    from . import dory_nr4_desktop_screen as transport
    from . import dory_packed_compiler_audit as audit
except ImportError:
    import dory_nr4_g1_linked as linked
    import dory_nr4_g1_process as process
    import dory_nr4_g1_runner as runner
    import dory_nr4_desktop_screen as transport
    import dory_packed_compiler_audit as audit


ROOT = Path(__file__).resolve().parents[2]
MAX_EXTRACTED_BYTES = 128*1024*1024


def command_valid(command, hashes):
    """Closed CPU-tool grammar; never accepts a fixture/benchmark executable."""
    runner.require(isinstance(command, list) and all(isinstance(x, str) for x in command),
                   "offline command structure")
    runner.require(len(command) >= 3, "offline command length")
    tool = Path(command[0])
    runner.require(tool.name == "cuobjdump.exe" and tool.is_absolute() and
                   runner.digest(tool) == linked.trusted_tools()["cuobjdump.exe"],
                   "offline tool identity")
    if command[1] == "--extract-elf":
        runner.require(len(command) == 4 and command[2] == "all", "extract scope")
    else:
        names = ",".join(audit.symbol(n, f) for n in (1, 4) for f in (113, 114))
        runner.require(len(command) == 5 and command[1] in
                       ("--dump-sass", "--dump-resource-usage") and
                       command[2:4] == ["--function", names], "dump scope")
    source = Path(command[-1])
    runner.require(source.is_absolute() and source.suffix in (".exe", ".cubin") and
                   set(hashes) == {str(tool), str(source)} and
                   all(runner.digest(p) == sha for p, sha in hashes.items()), "offline inputs")
    return True


def extracted_files(directory):
    paths = list(Path(directory).glob("*.cubin"))
    runner.require(len(paths) <= 32 and
                   sum(p.stat().st_size for p in paths) <= MAX_EXTRACTED_BYTES,
                   "extracted file count/bytes bound")
    return sorted(paths)


def check_cubin_dumps(sass, resources, expected):
    # Raw ELF dumps use "code for" rather than fatbin "arch =" banners.
    # Validate both the architecture banner and emitted ELF header flags,
    # then adapt ONLY that presentation difference for the retained parser.
    runner.require(set(re.findall(r"^\s*code for (\S+)\s*$", sass, re.MULTILINE)) == {"sm_120"},
                   "cubin architecture banner")
    flags = re.findall(r'\.headerflags\s+@"([^"]+)"', sass)
    runner.require(flags and all("EF_CUDA_SM120" in f and "EF_CUDA_64BIT_ADDRESS" in f
                                for f in flags), "cubin ELF header flags")
    return linked.check_dumps("arch = sm_120\n"+sass, resources, expected)


def invoke(command, directory):
    """Nonce-fenced private Windows Job, no shell or arbitrary operation."""
    runner.require(sys.platform == "win32", "Windows offline containment")
    hashes = {p: runner.digest(p) for p in (command[0], command[-1])}
    command_valid(command, hashes)
    directory = Path(directory).resolve()
    directory.mkdir(exist_ok=False)
    nonce = secrets.token_hex(32)
    request = directory/"request.private.json"
    request.write_text(json.dumps(dict(command=command, hashes=hashes, nonce=nonce)))
    out, err = directory/"stdout.private", directory/"stderr.private"
    child = job = None
    try:
        with out.open("xb") as stdout, err.open("xb") as stderr:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                      "--offline-child", str(request)],
                                     stdin=subprocess.PIPE, stdout=stdout, stderr=stderr,
                                     cwd=directory, creationflags=subprocess.CREATE_NO_WINDOW)
            job = process.assign_job(child.pid)
            runner.require(job is not None, "offline asset Job assignment")
            child.stdin.write((nonce+"\n").encode())
            child.stdin.close()
            deadline = time.monotonic()+60
            while True:
                runner.require(out.stat().st_size <= 8*1024*1024 and
                               err.stat().st_size <= 65536, "offline log bound")
                extracted_files(directory)
                remaining = deadline-time.monotonic()
                runner.require(remaining > 0, "offline asset deadline")
                try:
                    code = child.wait(timeout=min(.025, remaining))
                    break
                except subprocess.TimeoutExpired:
                    pass
            drain = time.monotonic()+.5
            while process.job_active(job) and time.monotonic() < drain:
                time.sleep(.01)
            runner.require(code == 0 and process.job_active(job) == 0,
                           "offline tool exit/descendant cleanup")
    finally:
        if job is not None:
            transport.terminate_job(job)
        if child is not None:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=10)
            if child.stdin and not child.stdin.closed:
                child.stdin.close()
        transport.files_released([out, err])
    runner.require(err.stat().st_size == 0 and out.stat().st_size <= 8*1024*1024,
                   "offline final logs")
    command_valid(command, hashes)
    extracted_files(directory)
    return out.read_text()


def prepare(identity, tool, nvdisasm, directory):
    """Extract both modes; match cubin code/resources against original baselines."""
    runner.check_identity(identity)
    tool, nvdisasm = Path(tool).resolve(), Path(nvdisasm).resolve()
    trusted = linked.trusted_tools()
    runner.require(all(runner.digest(p) == trusted[p.name] for p in (tool, nvdisasm)),
                   "offline extraction tools")
    directory = Path(directory).resolve()
    directory.mkdir(exist_ok=False)
    cage = directory/"tools"
    cage.mkdir()
    for p in (tool, nvdisasm):
        (cage/p.name).write_bytes(p.read_bytes())
    tool = cage/tool.name
    baseline_path = ROOT/"docs/experiments/dory-native/nr4-float-code-cache-compile-g0.json"
    baseline = json.loads(baseline_path.read_text())
    receipt = dict(passed=False, scope="offline cubin extraction/code identity only",
                   gpu_runs=0, performance_qualified=False, modes=[],
                   baseline_lf_sha256=hashlib.sha256(
                       baseline_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest())
    try:
        for mode, key in ((0, "reference"), (1, "candidate")):
            source = str(Path(identity[key]["path"]).resolve())
            prior = linked.check_linked_identity(identity[key])
            invoke([str(tool), "--extract-elf", "all", source], directory/f"extract{mode}")
            matches = []
            names = ",".join(audit.symbol(n, f) for n in (1, 4) for f in (113, 114))
            for index, cubin in enumerate(extracted_files(directory/f"extract{mode}")):
                sass = invoke([str(tool), "--dump-sass", "--function", names, str(cubin)],
                              directory/f"mode{mode}-file{index}-sass")
                # Other translation units may contain no target functions.
                if not any("Function : "+audit.symbol(n, f) in sass
                           for n in (1, 4) for f in (113, 114)):
                    continue
                resources = invoke([str(tool), "--dump-resource-usage", "--function", names,
                                    str(cubin)], directory/f"mode{mode}-file{index}-resources")
                functions = check_cubin_dumps(sass, resources,
                                               baseline["comparison"]["modes"][mode]["functions"])
                runner.require(all(f["copies"] == 1 for f in functions), "unique cubin kernels")
                matches.append(dict(path=str(cubin), sha256=runner.digest(cubin),
                                    functions=functions, sass_sha256=runner.digest(
                                        directory/f"mode{mode}-file{index}-sass/stdout.private"),
                                    resources_sha256=runner.digest(
                                        directory/f"mode{mode}-file{index}-resources/stdout.private")))
            runner.require(matches and all(f["copies"] == len(matches) for f in prior["functions"]),
                           "all original target copies accounted for")
            receipt["modes"].append(dict(macro=mode, source_exe_sha256=identity[key]["sha256"],
                                        module=matches[0], equivalent_modules=matches,
                                        selection="lexicographically first;all original copies match code/resources"))
            runner.check_identity(identity)
        receipt["passed"] = True
    except BaseException as error:
        receipt["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (directory/"assets.private.json").write_text(json.dumps(receipt, indent=2)+"\n")
    return receipt


def bootstrap(path):
    request = json.loads(Path(path).read_text())
    runner.require(sys.stdin.buffer.readline().decode().strip() == request["nonce"], "start fence")
    command_valid(request["command"], request["hashes"])
    # Only checksum-bound tools in the private executable directory/System32.
    environment = dict(os.environ, PATH=str(Path(request["command"][0]).parent)+os.pathsep+
                       str(Path(os.environ["SystemRoot"])/"System32"))
    return subprocess.run(request["command"], stdin=subprocess.DEVNULL, env=environment,
                          creationflags=subprocess.CREATE_NO_WINDOW).returncode


if __name__ == "__main__":
    runner.require(len(sys.argv) == 3 and sys.argv[1] == "--offline-child",
                   "offline helper entry")
    sys.exit(bootstrap(sys.argv[2]))
