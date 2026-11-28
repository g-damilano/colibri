import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class NativeRequestTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "CPU MSVC harness")
    def test_actual_header_with_cpu_only_compiler(self):
        setup = Path(os.environ.get("DORY_MSVC_SETUP", str(
            Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode/dory-msvc/setup_x64.cmd")))
        if not setup.exists():
            self.skipTest("private MSVC setup unavailable")
        header = Path(__file__).with_name("dory_nr4_request.h").read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "request.h").write_bytes(header)
            (root / "test.cpp").write_text(r'''
#include "request.h"
#include <cassert>
#include <cstdio>
int main() {
    const char *args[] = {"worker", "--case", "114", "768", "9", "8",
                         "158", "101376", "0", "weights.u32", "input.f32", "output.f32"};
    Nr4Request r = {};
    assert(nr4_parse_request(12,args,r));
    assert(r.fmt==114 && r.I==768 && r.rowWords==158 && r.device==0 && r.S==8);
    const char *bad[] = {"", "-1", "+1", " 1", "1 ", "1.0", "1e2",
                         "2147483648", "99999999999999999999999999", "0x100"};
    int checks=1;
    for(int index=2;index<=8;++index) for(auto text:bad) {
        const char *old=args[index];args[index]=text;
        assert(!nr4_parse_request(12,args,r));args[index]=old;++checks;
    }
    for(int index : {2,3,4,5,6}) {
        const char *old=args[index];args[index]="0";
        assert(!nr4_parse_request(12,args,r));args[index]=old;++checks;
    }
    const int index[] = {2,3,3,4,5,6};
    const char *values[] = {"115","128","22784","10","9","157"};
    for(int j=0;j<6;++j) {
        const char *old=args[index[j]];args[index[j]]=values[j];
        assert(!nr4_parse_request(12,args,r));args[index[j]]=old;++checks;
    }
    assert(r.fmt==114 && r.I==768 && r.rowWords==158); // failure left out unchanged
    args[7]=nullptr;assert(!nr4_parse_request(12,args,r));args[7]="101376";++checks;
    args[11]=nullptr;assert(!nr4_parse_request(12,args,r));args[11]="output.f32";++checks;
    const char *old=args[11];args[11]=args[9];assert(!nr4_parse_request(12,args,r));
    args[11]=args[10];assert(!nr4_parse_request(12,args,r));args[11]=old;
    args[11]="";assert(!nr4_parse_request(12,args,r));args[11]=old;
    assert(!nr4_parse_request(11,args,r));assert(!nr4_parse_request(13,args,r));
    assert(!nr4_parse_request(12,nullptr,r));checks+=6;
    args[2]="113";args[3]="256";args[6]="44";
    assert(nr4_parse_request(12,args,r));++checks;
    args[7]="0";assert(nr4_parse_request(12,args,r));++checks; // dispatch rejection, not bad input
    std::printf("PASS CPU request checks=%d; no CUDA dependencies\n",checks);
}
'''.replace('#include <cstdio>', '#include <cstdio>\n#include <initializer_list>'))
            (root / "build.cmd").write_text(
                f'@echo off\ncall "{setup}"\nif errorlevel 1 exit /b 1\n'
                'cl /nologo /std:c++17 /W4 /WX /O2 /EHsc test.cpp /Fe:test.exe\nexit /b %errorlevel%\n')
            build = subprocess.run(["cmd", "/d", "/c", "build.cmd"], cwd=root,
                                   capture_output=True, timeout=60,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(build.returncode, 0, build.stdout.decode(errors="replace") + build.stderr.decode(errors="replace"))
            result = subprocess.run([str(root / "test.exe")], capture_output=True, timeout=10,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(b"PASS CPU request checks=92", result.stdout)
            self.assertEqual(hashlib.sha256((root / "request.h").read_bytes()).digest(),
                             hashlib.sha256(header).digest())
