/* Compile-only fixture worker. No runnable device admission is wired yet.
 * Build against the VERIFIED isolated candidate backend, never main's header.
 * No historical DLL identity is implied by this new translation unit. */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <climits>
#include <cmath>
#ifndef DORY_NR4_BACKEND
#error DORY_NR4_BACKEND_must_name_verified_isolated_backend_cuda_cu
#endif
#ifndef COLI_CUDA_BD_NR4_FLOAT_CODES
#error COLI_CUDA_BD_NR4_FLOAT_CODES_must_be_explicit
#endif
#if COLI_CUDA_BD_NR4_FLOAT_CODES != 0 && COLI_CUDA_BD_NR4_FLOAT_CODES != 1
#error invalid_compile_mode
#endif
#include DORY_NR4_BACKEND

static void check_cuda(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

static std::vector<unsigned char> read_exact(const char *path, size_t count) {
    FILE *f = fopen(path, "rb");
    if (!f) throw std::runtime_error("input open");
    std::vector<unsigned char> data(count);
    bool ok = fread(data.data(), 1, count, f) == count && fgetc(f) == EOF;
    fclose(f);
    if (!ok) throw std::runtime_error("input length");
    return data;
}

struct Nr4Request {
    int device, fmt, I, O, S, rowWords;
    size_t cap;
    const char *weights, *activations, *output;
};

/* Future admitted entry point: parent must bind source/compiler/binary/code
 * identity, fixture hashes, exclusive owner and full interval evidence first.
 * The executable main below intentionally never calls this function. */
extern "C" int dory_nr4_prepared_device_case(const Nr4Request *request) {
    if (!request) return 2;
    const Nr4Request &r = *request;
    // Bounds match this finite fixture corpus and precede CUDA or allocation.
    if (r.device < 0 || (r.fmt != 113 && r.fmt != 114) ||
        r.I <= 0 || r.I > 22528 || r.I % 256 ||
        r.O <= 0 || r.O > 9 || r.S <= 0 || r.S > 8 ||
        r.rowWords != (r.I / 256 * (r.fmt == 113 ? 176 : 210) + 3) / 4 ||
        !r.weights || !r.activations || !r.output || r.cap > INT_MAX) return 2;
    float *xd = nullptr, *yd = nullptr;
    bd_u32 *wd = nullptr;
    cudaStream_t stream = nullptr;
    int result = 1;
    try {
        size_t wn = (size_t)r.O * r.rowWords * 4;
        size_t xn = (size_t)r.S * r.I * 4, yn = (size_t)r.S * r.O * 4;
        auto w = read_exact(r.weights, wn), x = read_exact(r.activations, xn);
        int nr = r.S < 4 ? r.S : 4;
        while (nr > 1 && bd_gemv_f_smem(r.I, nr) > r.cap) --nr;
        size_t shared = bd_gemv_f_smem(r.I, nr);
        // No CUDA initialization at all for expected dispatch rejections.
        if (shared > r.cap) {
            std::puts("{\"status\":\"rejected\",\"launches\":0}");
            return 0;
        }
        // A fresh process per case; don't reuse cached selectors/opt-in state.
#ifdef _WIN32
        if (_putenv_s("COLI_CUDA_BD_FLOAT_STATIC", "1") ||
            _putenv_s("COLI_CUDA_BD_FLOAT_PACKED", "1") ||
            _putenv_s("COLI_CUDA_BD_FLOAT_PACKED_DECODE", "1"))
            throw std::runtime_error("selector environment");
#else
        if (setenv("COLI_CUDA_BD_FLOAT_STATIC", "1", 1) ||
            setenv("COLI_CUDA_BD_FLOAT_PACKED", "1", 1) ||
            setenv("COLI_CUDA_BD_FLOAT_PACKED_DECODE", "1", 1))
            throw std::runtime_error("selector environment");
#endif
        check_cuda(cudaSetDevice(r.device));
        cudaDeviceProp prop;
        check_cuda(cudaGetDeviceProperties(&prop, r.device));
        size_t queried = prop.sharedMemPerBlockOptin > 48 * 1024 ?
                         prop.sharedMemPerBlockOptin : 48 * 1024;
        if (r.cap > queried) throw std::runtime_error("unsupported fixture shared cap");
        check_cuda(cudaStreamCreate(&stream));
        check_cuda(cudaMalloc(&wd, wn));
        check_cuda(cudaMalloc(&xd, xn));
        check_cuda(cudaMalloc(&yd, yn));
        check_cuda(cudaMemcpyAsync(wd, w.data(), wn, cudaMemcpyHostToDevice, stream));
        check_cuda(cudaMemcpyAsync(xd, x.data(), xn, cudaMemcpyHostToDevice, stream));
        // Unwritten output remains NaN, never a false all-zero parity pass.
        check_cuda(cudaMemsetAsync(yd, 0xff, yn, stream));
        // Direct float launcher, not backend integer/MMQ/GEMM dispatch.
        if (!bd_gemv_f_launch(yd, xd, wd, nullptr, r.fmt, r.I, r.O, r.rowWords,
                              r.S, r.cap, stream)) throw std::runtime_error("float launch refused");
        check_cuda(cudaGetLastError());
        check_cuda(cudaStreamSynchronize(stream));
        std::vector<float> y(yn / 4);
        check_cuda(cudaMemcpy(y.data(), yd, yn, cudaMemcpyDeviceToHost));
        for (float v : y) if (!std::isfinite(v)) throw std::runtime_error("nonfinite output");
        FILE *out = fopen(r.output, "wb");
        if (!out) throw std::runtime_error("output open");
        bool ok = fwrite(y.data(), 1, yn, out) == yn;
        if (fclose(out) || !ok) throw std::runtime_error("output write");
        // These are host launch parameters, not an independently traced kernel.
        std::printf("{\"status\":\"ok\",\"launches\":1,\"macro\":%d,"
                    "\"float_path\":true,\"packed\":true,\"runtime_nr\":%d,"
                    "\"template_nr\":%d,\"shared\":%zu,\"requested_cap\":%zu,"
                    "\"queried_cap\":%zu,\"grid\":[%d,%d],\"threads\":256,"
                    "\"launch_error_checked\":true,\"synchronized\":true}\n",
                    COLI_CUDA_BD_NR4_FLOAT_CODES, nr, nr > 1 ? 4 : 1,
                    shared, r.cap, queried, (r.O + 7) / 8, (r.S + nr - 1) / nr);
        result = 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
    }
    // Cleanup errors invalidate an otherwise successful case.
    if (yd && cudaFree(yd) != cudaSuccess) result = 1;
    if (xd && cudaFree(xd) != cudaSuccess) result = 1;
    if (wd && cudaFree(wd) != cudaSuccess) result = 1;
    if (stream && cudaStreamDestroy(stream) != cudaSuccess) result = 1;
    return result;
}

int main() {
    // Fail before explicit CUDA calls; no token/env/file bypass. A future
    // qualified provider + reviewed adapter must be integrated before wiring
    // the prepared entry point. This executable is NOT run in CPU validation.
    std::fputs("GPU HOLD: exclusive ownership/interval provider not integrated\n", stderr);
    return 3;
}
