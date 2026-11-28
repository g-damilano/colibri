import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import psutil
from tools import dory_nr4_g1_fixtures as fixtures
from tools import dory_nr4_g1_runner as runner
from tools import dory_nr4_g1_process as adapter
from tools import dory_nr4_g1_linked as linked
from tools import dory_packed_compiler_audit as audit


WORKER = r'''
import sys,json,pathlib,struct,time,subprocess,os
MODE = MODE_VALUE
BEHAVIOR = BEHAVIOR_VALUE
assert sys.argv[1] == "--case"
fmt,I,O,S,rw,cap,device = map(int,sys.argv[2:9])
w,x,out = map(pathlib.Path,sys.argv[9:12])
assert len(w.read_bytes()) == O*rw*4 and len(x.read_bytes()) == S*I*4
assert all(os.environ.get(k) == "1" for k in
    ("COLI_CUDA_BD_FLOAT_STATIC","COLI_CUDA_BD_FLOAT_PACKED","COLI_CUDA_BD_FLOAT_PACKED_DECODE"))
if BEHAVIOR in ("timeout_tree","orphan"):
    code = "import subprocess,sys,time,json,os,pathlib\n" + \
           "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],creationflags=subprocess.CREATE_NO_WINDOW)\n" + \
           "pathlib.Path(sys.argv[1]).write_text(json.dumps([os.getpid(),p.pid]))\n" + \
           "time.sleep(60)\n"
    script=out.parent/"child.py";script.write_text(code)
    subprocess.Popen([sys.executable,str(script),str(out.parent/"pids.json")],
                     creationflags=subprocess.CREATE_NO_WINDOW)
    while not (out.parent/"pids.json").exists():time.sleep(.01)
    if BEHAVIOR == "orphan":sys.exit(0)
    time.sleep(60)
nr=min(S,4);shared=lambda n:n*(I//4+(I//4>>3)+1)*16
while nr>1 and shared(nr)>cap:nr-=1
if shared(nr)>cap:
    print(json.dumps(dict(status="rejected",launches=0)));sys.exit(0)
if BEHAVIOR=="bad_json":print("{bad");sys.exit(0)
if BEHAVIOR=="log_flood":print("x"*70000);sys.exit(0)
out.write_bytes(struct.pack("<f",1.)*(S*O))
if BEHAVIOR=="partial":out.write_bytes(b"x")
if BEHAVIOR=="nan":out.write_bytes(struct.pack("<I",0x7fc00000)*(S*O))
print(json.dumps(dict(status="ok",launches=1,macro=MODE,float_path=True,packed=True,
    runtime_nr=nr,template_nr=4 if nr>1 else 1,shared=shared(nr),requested_cap=cap,
    queried_cap=99*1024,grid=[(O+7)//8,(S+nr-1)//nr],threads=256,
    device=device,launch_error_checked=True,synchronized=True)))
if BEHAVIOR=="exit_failure":sys.exit(7)
'''


@unittest.skipUnless(sys.platform == "win32", "real private Windows Job qualification")
class ProcessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.corpus = Path(cls.tmp.name) / "corpus"
        cls.manifest, cls.manifest_sha = fixtures.prepare(cls.corpus)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.tmp_case = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_case.cleanup)
        self.root = Path(self.tmp_case.name)
        self.case = next(c for c in self.manifest["cases"] if c["rows"] == 3)
        self.identity = dict(schema=1, kind="cpu_protocol_standin", device=0,
                             manifest_sha256=self.manifest_sha,
                             interpreter=dict(path=sys.executable, sha256=runner.digest(sys.executable)),
                             adapter_sha256=runner.digest(adapter.__file__),
                             sources=[dict(path=adapter.__file__, sha256=runner.digest(adapter.__file__))])
        self.configure("ok")

    def configure(self, behavior):
        for mode, macro in (("reference", 0), ("candidate", 1)):
            path = self.root / f"{mode}.py"
            path.write_text(WORKER.replace("MODE_VALUE", str(macro)).replace("BEHAVIOR_VALUE", repr(behavior)))
            self.identity[mode] = dict(path=str(path), sha256=runner.digest(path), macro=macro)

    def make_adapter(self, name="process", timeout=5):
        return adapter.ProcessAdapter(self.root / name, cpu_test=True, timeout=timeout)

    def test_real_process_pair_and_rejection(self):
        process = self.make_adapter()
        a = process(self.corpus, self.case, "reference", self.identity)
        b = process(self.corpus, self.case, "candidate", self.identity)
        self.assertTrue(a["cleanup_verified"] and b["cleanup_verified"])
        self.assertTrue(runner.compare_buffers(a["output"], b["output"], self.case["output_bytes"])["bitwise_equal"])
        reject = next(c for c in self.manifest["cases"] if c["expected_dispatch"] is None)
        response = process(self.corpus, reject, "reference", self.identity)
        self.assertEqual(response["output"], b"")
        self.assertEqual(response["launches"], 0)

    def test_bad_exit_json_size_and_flood(self):
        for behavior in ("exit_failure", "bad_json", "partial", "log_flood"):
            with self.subTest(behavior=behavior):
                self.configure(behavior)
                with self.assertRaises((runner.GateError, ValueError)):
                    self.make_adapter(behavior)(self.corpus, self.case, "reference", self.identity)

    def test_nonfinite_output_cannot_pass_comparison(self):
        self.configure("nan")
        response = self.make_adapter()(self.corpus, self.case, "reference", self.identity)
        with self.assertRaisesRegex(runner.GateError, "nonfinite"):
            runner.compare_buffers(response["output"], response["output"], self.case["output_bytes"])

    def test_timeout_and_exiting_intermediate_descendants(self):
        for behavior in ("timeout_tree", "orphan"):
            with self.subTest(behavior=behavior):
                self.configure(behavior)
                process = self.make_adapter(behavior, timeout=3)
                with self.assertRaises((runner.GateError, TimeoutError)):
                    process(self.corpus, self.case, "reference", self.identity)
                pids = json.loads((self.root / behavior / "1/pids.json").read_text())
                self.assertTrue(all(not psutil.pid_exists(pid) for pid in pids))

    def test_failed_assignment_never_releases_target(self):
        with patch.object(adapter, "assign_job", return_value=None):
            with self.assertRaisesRegex(runner.GateError, "assignment"):
                self.make_adapter()(self.corpus, self.case, "reference", self.identity)
        self.assertFalse((self.root / "process/1/output.f32").exists())

    def test_cleanup_error_invalidates_success(self):
        from tools import dory_boundary_controller as controller
        actual = controller.terminate_job
        def fail(job):
            actual(job)
            raise runner.GateError("injected cleanup failure")
        with patch.object(controller, "terminate_job", side_effect=fail):
            with self.assertRaisesRegex(runner.GateError, "cleanup"):
                self.make_adapter()(self.corpus, self.case, "reference", self.identity)

    def test_cuda_identity_denied_before_spawn(self):
        self.identity["kind"] = "cuda_fixture_worker"
        process = self.make_adapter()
        with patch.object(adapter.subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(runner.GateError, "GPU HOLD"):
                process(self.corpus, self.case, "reference", self.identity)
            spawn.assert_not_called()


def pe_bytes():
    data = bytearray(1024)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 60, 128)
    data[128:132] = b"PE\0\0"
    struct.pack_into("<HH", data, 132, 0x8664, 1)
    struct.pack_into("<HH", data, 148, 240, 2)
    struct.pack_into("<H", data, 152, 0x20B)
    struct.pack_into("<I", data, 168, 0x1000)
    struct.pack_into("<I", data, 208, 0x2000)
    struct.pack_into("<IIII", data, 400, 16, 0x1000, 16, 512)
    struct.pack_into("<I", data, 428, 0x20000000)
    return data


class LinkedChecksTests(unittest.TestCase):
    def test_pe_header_not_suffix_and_dll_object_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "worker.anything"
            data = pe_bytes()
            path.write_bytes(data)
            self.assertEqual(linked.pe_executable(path)["machine"], "AMD64")
            for field, value, fmt in ((148, 0, "<H"), (150, 0x2002, "<H"),
                                      (132, 0x14C, "<H"), (168, 0, "<I"),
                                      (412, 2000, "<I")):
                with self.subTest(field=field):
                    changed = bytearray(data)
                    struct.pack_into(fmt, changed, field, value)
                    path.write_bytes(changed)
                    with self.assertRaises(runner.GateError):
                        linked.pe_executable(path)

    def test_all_symbols_encodings_and_resources_bound(self):
        expected, sass, resources = [], "arch = sm_120\n", ""
        for nr in (1, 4):
            for fmt in (113, 114):
                body = "/*0000*/ EXIT ; /* 0x0000000000000001 */\n/* 0x0000000000000002 */\n"
                encoding = audit.encoding_hash(audit.instructions(body))
                expected.append(dict(nr=nr, format=fmt, encoding_sha256=encoding,
                                     registers=48, stack_bytes=0, static_shared_bytes=1024, local_bytes=0))
                sass += f"Function : {audit.symbol(nr, fmt)}\n{body}"
                resources += f"Function {audit.symbol(nr, fmt)}:\n REG:48 STACK:0 SHARED:1024 LOCAL:0\n"
        self.assertEqual(len(linked.check_dumps(sass, resources, expected)), 4)
        for bad_sass, bad_resources in ((sass.replace("0000000000000001", "0000000000000003", 1), resources),
                                         (sass, resources.replace("REG:48", "REG:80", 1)),
                                         (sass.replace("sm_120", "sm_90"), resources),
                                         (sass, "")):
            with self.assertRaises((runner.GateError, ValueError)):
                linked.check_dumps(bad_sass, bad_resources, expected)

    def test_missing_linked_receipt_is_not_identity(self):
        with self.assertRaisesRegex(runner.GateError, "missing linked"):
            linked.check_linked_identity(dict(path="worker.exe", macro=1))

    def test_unqualified_tool_cannot_execute_as_disassembler(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "worker.exe"
            binary.write_bytes(pe_bytes())
            with patch.object(linked, "offline_dump") as run:
                with self.assertRaisesRegex(runner.GateError, "tool identity"):
                    linked.inspect_linked(binary, binary, binary, 0, Path(tmp) / "dump")
                run.assert_not_called()

    def test_recheck_requires_fresh_extraction_agreement(self):
        prior = dict(binary_sha256="pinned", functions=[dict(nr=4)])
        with patch.object(linked, "check_linked_identity", return_value=prior), (
                patch.object(linked, "inspect_linked", return_value=dict(prior, binary_sha256="wrong"))):
            with self.assertRaisesRegex(runner.GateError, "re-extraction"):
                linked.recheck_linked_identity(dict(path="worker.exe", macro=0), "tool", "nv", "new")

    def test_receipt_artifact_dump_mode_and_tool_binding(self):
        # Synthetic PE/protocol metadata, not a linked CUDA worker. Encoding
        # parsing is exercised independently in test_all_symbols_* above.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary, path = root / "worker.exe", root / "linked.json"
            binary.write_bytes(pe_bytes())
            for name in ("sass", "resources"):
                (root / f"{name}.txt").write_text("synthetic unit-test dump")
            baseline = Path(linked.__file__).resolve().parents[2] / (
                "docs/experiments/dory-native/nr4-float-code-cache-compile-g0.json")
            trusted = linked.trusted_tools()
            receipt = dict(schema=1, passed=True, macro=0, binary_sha256=runner.digest(binary),
                           gpu_runs=0, gpu_execution="HOLD", tool_sha256=trusted["cuobjdump.exe"],
                           nvdisasm_sha256=trusted["nvdisasm.exe"], functions=[],
                           baseline_lf_sha256=fixtures.sha(baseline.read_bytes().replace(b"\r\n", b"\n")),
                           dumps={k: runner.digest(root / f"{k}.txt") for k in ("sass", "resources")})
            path.write_text(json.dumps(receipt))
            row = dict(path=str(binary), sha256=runner.digest(binary), macro=0,
                       linked_receipt=dict(path=str(path), sha256=runner.digest(path)))
            with patch.object(linked, "check_dumps", return_value=[]):
                self.assertEqual(linked.check_linked_identity(row)["binary_sha256"], row["sha256"])
                for field, value in (("macro", 1), ("binary_sha256", "stale"),
                                     ("tool_sha256", "wrong"), ("gpu_execution", "GO")):
                    with self.subTest(field=field):
                        path.write_text(json.dumps(dict(receipt, **{field: value})))
                        row["linked_receipt"]["sha256"] = runner.digest(path)
                        with self.assertRaises(runner.GateError):
                            linked.check_linked_identity(row)
                path.write_text(json.dumps(receipt))
                row["linked_receipt"]["sha256"] = runner.digest(path)
                (root / "sass.txt").write_text("changed")
                with self.assertRaisesRegex(runner.GateError, "dump changed"):
                    linked.check_linked_identity(row)
