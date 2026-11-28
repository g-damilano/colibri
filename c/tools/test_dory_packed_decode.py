"""CPU-check the actual experimental CUDA integer decoder (no CUDA/GPU required)."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def harness(source):
    start = source.index("template <int T>\n__device__ __forceinline__ void bdf_decode_packed")
    end = source.index("/* The float form for every block type", start)
    packed = source[start:end]
    start = source.index("} else if (t == 12 || t == 13) {   /* Q4_K, Q5_K */")
    start = source.index("\n", start)
    end = source.index("} else if (t == 14) {   /* Q6_K */", start)
    q5 = source[start:end]
    start = source.index("\n", end)
    end = source.index("} else if (t == 16) {   /* IQ2_XXS */", start)
    q6 = source[start:end]
    return r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#define __device__
#define __forceinline__ inline
#define __restrict__ __restrict
#pragma warning(disable:4068)
typedef unsigned int bd_u32;
static size_t row_words;
bd_u32 bd_w(const bd_u32 *W, bd_u32 i) { assert(i < row_words); return W[i]; }
bd_u32 bd_ldu(const bd_u32 *W, bd_u32 b) {
    bd_u32 a = b >> 2;
    return (b & 2u) == 0u ? bd_w(W, a) : (bd_w(W, a) >> 16) | (bd_w(W, a + 1u) << 16);
}
// Exact finite binary16 -> binary32; tests deliberately exclude NaN/Inf scales.
float bd_h2f(bd_u32 h) {
    h &= 65535u;
    int e = (h >> 10) & 31u;
    float v = std::ldexp((float)((h & 1023u) + (e ? 1024u : 0u)), e ? e - 25 : -24);
    return (h & 32768u) ? -v : v;
}
float bd_f16at(const bd_u32 *W, bd_u32 b) { return bd_h2f(bd_w(W, b >> 2) >> ((b & 2u) * 8u)); }
bd_u32 bd_u8at(const bd_u32 *W, bd_u32 b) { return (bd_w(W, b >> 2) >> ((b & 3u) * 8u)) & 255u; }
bd_u32 bd_u16at(const bd_u32 *W, bd_u32 b) { return (bd_w(W, b >> 2) >> ((b & 2u) * 8u)) & 65535u; }
#define BD_U8(o) bd_u8at(W, (o))
void reference(int t, const bd_u32 *W, bd_u32 u, int *wv,
               float &sA, float &mA, float &sB, float &mB) {
    sA = mA = sB = mB = 0.f;
    bd_u32 e0 = (u * 32u) % 256u, off = ((u * 32u) / 256u) * (t == 13 ? 176u : 210u), g0 = e0 / 16u;
    auto ld32 = [&](bd_u32 o) -> bd_u32 {
        bd_u32 a = o >> 2, sh = (o & 3u) << 3, lo = bd_w(W, a);
        return sh == 0u ? lo : (lo >> sh) | (bd_w(W, a + 1u) << (32u - sh));
    };
    auto f16 = [&](bd_u32 o) -> float { return bd_h2f(ld32(o)); };
    if (t == 13) {
""" + q5 + "} else {\n" + q6 + "}\n}\n" + packed + r"""
int main() {
    std::mt19937 rng(0x514b364bu);
    const unsigned blocks = 8192;
    for (int t : {13, 14}) {
        unsigned bytes = t == 13 ? 176u : 210u;
        // Original f16(ld32) reads one guard word for a row's final Q6_K half.
        row_words = (blocks * bytes + 3u) / 4u + 1u;
        std::vector<bd_u32> W(row_words);
        auto *p = reinterpret_cast<unsigned char *>(W.data());
        for (unsigned b = 0; b < blocks; ++b) {
            for (unsigned j = 0; j < bytes; ++j)
                p[b * bytes + j] = b == 0 ? 0 : b == 1 ? 255 : (unsigned char)rng();
            // Finite positive/negative/zero/subnormal scales; metadata/code bytes unrestricted.
            for (unsigned j = 0; j < (t == 13 ? 2u : 1u); ++j) {
                unsigned h = rng() & 65535u;
                if ((h & 0x7c00u) == 0x7c00u) h ^= 0x0400u;
                unsigned at = b * bytes + (t == 13 ? 2u * j : 208u);
                p[at] = (unsigned char)h; p[at + 1u] = (unsigned char)(h >> 8);
            }
        }
        for (unsigned u = 0; u < blocks * 8u; ++u) {
            int a[32], b[32]; float sa[4], sb[4];
            reference(t, W.data(), u, a, sa[0], sa[1], sa[2], sa[3]);
            --row_words;   // The candidate must not require that reference-only guard word.
            if (t == 13) bdf_decode_packed<13>(W.data(), u, b, sb[0], sb[1], sb[2], sb[3]);
            else bdf_decode_packed<14>(W.data(), u, b, sb[0], sb[1], sb[2], sb[3]);
            ++row_words;
            if (std::memcmp(a, b, sizeof(a)) || std::memcmp(sa, sb, sizeof(sa))) {
                std::fprintf(stderr, "Mismatch t=%d u=%u\n", t, u);
                return 1;
            }
        }
    }
    std::puts("PASS: 131072 units, 4194304 integer codes, 524288 scale/min bit comparisons");
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--msvc-setup", type=Path, help="Optional private MSVC setup CMD")
    parser.add_argument("--output", type=Path, help="Write JSON check identity/results")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    source_path = root / "c/cuda_bd.cuh"
    source_bytes = source_path.read_bytes()
    code = harness(source_bytes.decode())
    # All generated files stay inside this worktree and are removed after the check.
    with tempfile.TemporaryDirectory(prefix=".packed-check-", dir=root) as directory:
        path = Path(directory)
        (path / "check.cpp").write_text(code)
        setup = f'call "{args.msvc_setup.resolve()}" && ' if args.msvc_setup else ""
        command = setup + 'cl /nologo /EHsc /O2 /fp:strict /std:c++17 check.cpp /Fe:check.exe'
        (path / "build.cmd").write_text("@echo off\n" + command + "\n")
        build = subprocess.run(["cmd", "/d", "/c", "build.cmd"], cwd=path, capture_output=True, text=True)
        if build.returncode:
            raise RuntimeError(build.stdout + build.stderr)
        check = subprocess.run([str(path / "check.exe")], cwd=path, capture_output=True, text=True)
        if check.returncode:
            raise RuntimeError(f"CPU check exit {check.returncode}: " + check.stdout + check.stderr)
        result = {
            "passed": True,
            "kind": "CPU extracted actual helper vs original decoder branches; not GPU validation",
            "source": "c/cuda_bd.cuh",
            "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "harness_sha256": hashlib.sha256(code.encode()).hexdigest(),
            "executable_sha256": hashlib.sha256((path / "check.exe").read_bytes()).hexdigest(),
            "compile_command": command,
            "compile_output": build.stdout + build.stderr,
            "result": check.stdout.strip(),
        }
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
