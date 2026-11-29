from pathlib import Path
import tempfile
import unittest
from tools import dory_restore_sealed_compile as s


class SealedCompileTests(unittest.TestCase):
    def test_marker_before_wrapper_exit_and_no_command_expansion(self):
        text=s.batch("setup.cmd",["nvcc","-c","source.cu","-o","out.obj"],"marker.txt")
        self.assertLess(text.index('set "_DORY_COMPILER_EXIT='),text.index('>\"marker.txt\"'))
        self.assertLess(text.index('>\"marker.txt\"'),text.index("exit /b %_DORY_COMPILER_EXIT%"))
        for arg in("bad&path","bad%path","bad\npath"):
            with self.subTest(arg=arg),self.assertRaises(ValueError):s.batch(arg,["nvcc"],"marker")

    def test_compiler_exit_is_independent_hard_gate(self):
        r=dict(leaf_exit=0,bootstrap_exit=0,active_after_grace=0,timed_out=False,
               cleanup_verified=True,files_released=True,logs_within_bounds=True)
        self.assertTrue(s.overall(0,r))
        for code in(None,7,True):
            with self.subTest(code=code):self.assertFalse(s.overall(code,r))
        for key,value in(("leaf_exit",7),("bootstrap_exit",7),("active_after_grace",1),
                          ("cleanup_verified",False),("timed_out",True),("files_released",False)):
            with self.subTest(key=key):self.assertFalse(s.overall(0,dict(r,**{key:value})))

    def test_missing_and_corrupt_compiler_marker(self):
        home=Path(r"C:\Users\giaco\AppData\Local\Temp\opencode")
        if not home.exists():self.skipTest("approved scratch unavailable")
        with tempfile.TemporaryDirectory(dir=home)as tmp:
            f=Path(tmp)/"exit.txt";self.assertIsNone(s.compiler_status(f))
            for raw,want in((b"0\r\n",0),(b"7\n",7),(b"-1\n",-1)):
                f.write_bytes(raw);self.assertEqual(s.compiler_status(f),want)
            for raw in(b"",b"success",b"0 extra",b"9"*40):
                f.write_bytes(raw)
                with self.assertRaises(ValueError):s.compiler_status(f)

    def test_default_deny(self):
        with self.assertRaises(ValueError):s.run("home","out")
