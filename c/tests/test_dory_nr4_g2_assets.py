import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import dory_nr4_g2_assets as assets
from tools import dory_nr4_g1_runner as runner
from tools import dory_packed_compiler_audit as audit


class G2AssetTests(unittest.TestCase):
    def test_raw_cubin_architecture_adaptation_is_validated_not_assumed(self):
        sass = ' code for sm_120\n.headerflags @"EF_CUDA_64BIT_ADDRESS EF_CUDA_SM120"\n'
        with patch.object(assets.linked, "check_dumps", return_value=["matched"]) as check:
            self.assertEqual(assets.check_cubin_dumps(sass, "resources", []), ["matched"])
            self.assertEqual(check.call_args.args[0], "arch = sm_120\n"+sass)
            for bad in (sass.replace("code for sm_120", "code for sm_90"),
                        sass.replace("EF_CUDA_SM120", "EF_CUDA_SM90"), "arch = sm_120\n"):
                with self.assertRaises(runner.GateError):
                    assets.check_cubin_dumps(bad, "resources", [])

    def test_closed_grammar_and_input_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tool, source = root/"cuobjdump.exe", root/"source.exe"
            tool.write_bytes(b"offline")
            source.write_bytes(b"source")
            hashes = {str(p): runner.digest(p) for p in (tool, source)}
            valid = [str(tool), "--extract-elf", "all", str(source)]
            names = ",".join(audit.symbol(n, f) for n in (1, 4) for f in (113, 114))
            with patch.object(assets.linked, "trusted_tools", return_value={
                    "cuobjdump.exe": runner.digest(tool)}):
                self.assertTrue(assets.command_valid(valid, hashes))
                for flag in ("--dump-sass", "--dump-resource-usage"):
                    self.assertTrue(assets.command_valid(
                        [str(tool), flag, "--function", names, str(source)], hashes))
                for args in (valid+["extra"], [str(tool), "--extract-elf", "1", str(source)],
                             [str(source), "--extract-elf", "all", str(source)],
                             [str(tool), "--help", str(source)],
                             [str(tool), "--dump-sass", "--function", "other", str(source)],
                             [str(tool), "--extract-elf", "all", "relative.exe"]):
                    with self.subTest(args=args), self.assertRaises(runner.GateError):
                        assets.command_valid(args, hashes)
                source.write_bytes(b"changed")
                with self.assertRaises(runner.GateError):
                    assets.command_valid(valid, hashes)

    def test_extracted_count_and_bytes_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(assets.extracted_files(root), [])
            for i in range(33):
                (root/f"{i}.cubin").touch()
            with self.assertRaises(runner.GateError):
                assets.extracted_files(root)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root/"large.cubin").open("wb") as f:
                f.truncate(assets.MAX_EXTRACTED_BYTES+1)
            with self.assertRaises(runner.GateError):
                assets.extracted_files(root)

    def test_bootstrap_requires_fence_before_command_or_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = Path(tmp)/"request.json"
            request.write_text(json.dumps(dict(nonce="expected", command=[], hashes={})))
            import io
            with patch.object(assets.sys, "stdin") as stdin, \
                    patch.object(assets.subprocess, "run") as run:
                stdin.buffer = io.BytesIO(b"wrong\n")
                with self.assertRaisesRegex(runner.GateError, "fence"):
                    assets.bootstrap(request)
                run.assert_not_called()

    def test_preparation_denies_before_tools_if_identity_fails(self):
        with patch.object(assets.runner, "check_identity", side_effect=runner.GateError("identity")), \
                patch.object(assets, "invoke") as invoke:
            with self.assertRaisesRegex(runner.GateError, "identity"):
                assets.prepare({}, "missing", "missing", "missing")
            invoke.assert_not_called()
