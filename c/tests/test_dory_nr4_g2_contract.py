from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import dory_nr4_performance_protocol as protocol


@unittest.skipUnless(sys.platform == "win32", "MSVC CPU-only native contract")
class G2ContractTests(unittest.TestCase):
    def test_actual_native_header_matches_python_plan_and_denies_drift(self):
        setup = Path(r"C:\Users\giaco\AppData\Local\Temp\opencode\dory-msvc\setup_x64.cmd")
        if not setup.exists():
            self.skipTest("MSVC helper not available")
        tests = Path(__file__).resolve().parent
        text = r'''
#include <cstdio>
#include "dory_nr4_g2_contract.h"
int main() {
    for (const auto &s : nr4_g2_shapes)
        std::printf("%s %d %d %d %d %d %d\n",s.id,s.fmt,s.I,s.O,s.S,s.nr,s.rotating?1:0);
    if (nr4_g2_shape("other") || nr4_g2_shape(nullptr)) return 1;
    unsigned char good[] = "000111000000111111000111";
    if (!nr4_g2_schedule(good,24)) return 2;
    if (nr4_g2_schedule(good,23) || nr4_g2_schedule(nullptr,24)) return 3;
    good[0]='1'; if (nr4_g2_schedule(good,24)) return 4;
    good[0]='x'; if (nr4_g2_schedule(good,24)) return 5;
    if (nr4_g2_copies(0,100,0,true) || nr4_g2_copies(100,0,0,true) ||
        nr4_g2_copies(1,1,268435456,true) ||
        nr4_g2_copies((size_t)-1,100,0,true) ||
        nr4_g2_copies(67108864,1,0,true)) return 6;
    if (nr4_g2_copies(67108864,15052800,1000,true)!=10) return 7;
    if (nr4_g2_copies(0,100,0,false)!=1) return 8;
    char a0[]="worker", a1[]="--nr4-desktop-paired-v1";
    char a2[]="e3bed67bbc9d6ec037abb5378f81681a", a3[]="N1", empty[]="";
    char *argv[]={a0,a1,a2,a3,empty,empty,empty,empty,empty,empty};
    if (!nr4_g2_entry(10,argv) || nr4_g2_entry(9,argv)) return 9;
    a2[0]='0'; if (nr4_g2_entry(10,argv)) return 10;
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"contract.cpp").write_text(text)
            cmd = root/"build.cmd"
            cmd.write_text(f'@echo off\ncall "{setup}"\n'
                           f'cl /nologo /W3 /WX /I"{tests}" "{root/"contract.cpp"}" '
                           f'/Fe:"{root/"contract.exe"}"\nexit /b %errorlevel%\n')
            built = subprocess.run(["cmd","/d","/c",str(cmd)],cwd=root,capture_output=True,
                                   timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(built.returncode,0,built.stdout.decode(errors="replace"))
            result = subprocess.run([str(root/"contract.exe")],capture_output=True,timeout=5,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(result.returncode,0,result.stdout.decode())
            actual = [line.split() for line in result.stdout.decode().splitlines()]
            expected = [[s["id"],*[str(s[k])for k in
                         ("format","width","outputs","rows","runtime_nr")],
                         str(int(s["cache_block"]=="rotating_weights"))]
                        for s in protocol.make_plan()["shapes"]]
            self.assertEqual(actual, expected)
