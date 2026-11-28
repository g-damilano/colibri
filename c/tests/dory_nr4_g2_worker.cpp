// Driver-only paired worker; loads verified cubins, never recompiles kernels.
#include <cuda.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <stdexcept>
#include <chrono>
#include <algorithm>
#include "dory_nr4_g2_contract.h"

static void ck(CUresult code) {
    if (code != CUDA_SUCCESS) {
        const char *message = nullptr;
        cuGetErrorString(code, &message);
        throw std::runtime_error(message ? message : "CUDA driver failure");
    }
}
static void need(bool pass, const char *reason) {
    if (!pass) throw std::runtime_error(reason);
}
static std::vector<unsigned char> read_exact(const char *path, size_t n) {
    FILE *file = nullptr;
    need(!fopen_s(&file, path, "rb") && file != nullptr, "input open");
    std::vector<unsigned char> bytes(n);
    bool ok = std::fread(bytes.data(), 1, n, file) == n && std::fgetc(file) == EOF;
    if (std::fclose(file)) ok = false;
    need(ok, "input length/read/close");
    return bytes;
}
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b-a).count();
}
int main(int argc, char **argv) {
    // Malformed scope fails before any explicit CUDA call or file read.
    if (!nr4_g2_entry(argc, argv)) return 2;
    const Nr4G2Shape s = *nr4_g2_shape(argv[3]);
    CUcontext context = nullptr;
    CUdevice device = 0;
    CUmodule modules[2] = {};
    CUstream stream = nullptr;
    CUevent begin = nullptr, end = nullptr;
    CUdeviceptr weights = 0, x = 0, y = 0, tab = 0;
    int result = 1;
    try {
        const auto clock_start = Clock::now();
        const int row_words = (s.I/256*(s.fmt == 113 ? 176 : 210)+3)/4;
        const size_t wn = (size_t)s.O*row_words*4;
        const size_t xn = (size_t)s.S*s.I*4, yn = (size_t)s.S*s.O*4;
        auto w = read_exact(argv[6], wn), a = read_exact(argv[7], xn);
        auto schedule = read_exact(argv[8], 24);
        need(nr4_g2_schedule(schedule.data(), schedule.size()), "schedule balance/encoding");
        ck(cuInit(0));
        ck(cuDeviceGet(&device, 0));
        CUuuid uuid;
        ck(cuDeviceGetUuid(&uuid, device));
        const unsigned char expected[16] = {0xe3,0xbe,0xd6,0x7b,0xbc,0x9d,0x6e,0xc0,
                                            0x37,0xab,0xb5,0x37,0x8f,0x81,0x68,0x1a};
        need(!std::memcmp(uuid.bytes, expected, 16), "device UUID");
        int major = 0, minor = 0, cap = 0, l2 = 0;
        ck(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
        ck(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
        ck(cuDeviceGetAttribute(&cap, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device));
        ck(cuDeviceGetAttribute(&l2, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, device));
        need(major == 12 && minor == 0 && cap == 101376 && l2 > 0, "device CC/cap/L2");
        size_t copies = nr4_g2_copies((size_t)l2, wn, xn+2*yn, s.rotating);
        need(copies > 0, "allocation/rotation budget");
        ck(cuDevicePrimaryCtxRetain(&context, device));
        ck(cuCtxSetCurrent(context));
        CUfunction kernels[2] = {};
        int nr = s.nr, fmt = s.fmt, I = s.I, O = s.O, S = s.S, rw = row_words;
        const unsigned shared = (unsigned)((size_t)nr*(I/4+(I/4>>3)+1)*16);
        need(shared <= (unsigned)cap, "shared memory");
        char symbol[128];
        std::snprintf(symbol, sizeof(symbol),
                      "_Z18bd_gemv_f_packed_kILi%dELi%dEEvPfPKfPKjS4_iiiiii",
                      nr > 1 ? 4 : 1, fmt);
        for (int mode = 0; mode < 2; mode++) {
            ck(cuModuleLoad(&modules[mode], argv[4+mode]));
            ck(cuModuleGetFunction(&kernels[mode], modules[mode], symbol));
            int registers = 0, local = 0, static_shared = 0, binary = 0;
            ck(cuFuncGetAttribute(&registers, CU_FUNC_ATTRIBUTE_NUM_REGS, kernels[mode]));
            ck(cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernels[mode]));
            ck(cuFuncGetAttribute(&static_shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kernels[mode]));
            ck(cuFuncGetAttribute(&binary, CU_FUNC_ATTRIBUTE_BINARY_VERSION, kernels[mode]));
            const int want = nr == 1 ? (fmt == 113 ? 48 : 46) :
                             mode == 0 ? (fmt == 113 ? 76 : 79) : (fmt == 113 ? 78 : 80);
            need(registers == want && local == 0 && static_shared == 0 && binary == 120,
                 "loaded function resources/binary");
            ck(cuFuncSetAttribute(kernels[mode], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, cap));
        }
        ck(cuStreamCreate(&stream, CU_STREAM_DEFAULT));
        ck(cuEventCreate(&begin, CU_EVENT_DEFAULT));
        ck(cuEventCreate(&end, CU_EVENT_DEFAULT));
        ck(cuMemAlloc(&weights, copies*wn));
        ck(cuMemAlloc(&x, xn));
        ck(cuMemAlloc(&y, 2*yn));
        for (size_t copy = 0; copy < copies; copy++) ck(cuMemcpyHtoD(weights+copy*wn, w.data(), wn));
        ck(cuMemcpyHtoD(x, a.data(), xn));
        const unsigned gx = (unsigned)std::min((O+7)/8, 1024);
        const unsigned gy = (unsigned)((S+nr-1)/nr);
        unsigned launches = 0;
        auto launch = [&](int mode, size_t copy, int output_slot = 0) {
            need(++launches <= 24642, "launch budget");
            CUdeviceptr wd = weights+copy*wn, yd = y+(size_t)output_slot*yn;
            void *args[] = {&yd, &x, &wd, &tab, &fmt, &I, &O, &rw, &S, &nr};
            ck(cuLaunchKernel(kernels[mode], gx, gy, 1, 256, 1, 1, shared, stream, args, nullptr));
        };
        ck(cuMemsetD8(y, 255, 2*yn));
        launch(0, 0);
        launch(1, 0, 1);
        ck(cuStreamSynchronize(stream));
        std::vector<float> outputs(2*yn/4);
        ck(cuMemcpyDtoH(outputs.data(), y, 2*yn));
        for (float v : outputs) need(std::isfinite(v), "nonfinite/unwritten output");
        need(!std::memcmp(outputs.data(), (unsigned char *)outputs.data()+yn, yn), "large-O parity");
        FILE *out = nullptr;
        need(!fopen_s(&out, argv[9], "wb") && out != nullptr, "output open");
        bool ok = std::fwrite(outputs.data(), 1, 2*yn, out) == 2*yn;
        if (std::fclose(out)) ok = false;
        need(ok, "output write/close");
        for (int mode = 0; mode < 2; mode++) {
            for (unsigned j = 0; j < 32; j++) launch(mode, j%copies);
            ck(cuStreamSynchronize(stream));
        }
        std::printf("{\"kind\":\"identity\",\"shape\":\"%s\",\"device\":0,\"cc\":120,"
                    "\"cap\":%d,\"l2_bytes\":%d,\"copies\":%zu,\"owned_bytes\":%zu,"
                    "\"runtime_nr\":%d,\"template_nr\":%d,\"shared\":%u,\"grid\":[%u,%u],"
                    "\"threads\":256,\"large_o_bitwise_equal\":true}\n",
                    s.id, cap, l2, copies, copies*wn+xn+2*yn, nr, nr > 1 ? 4 : 1, shared, gx, gy);
        double total_event = 0;
        double rc_first[4] = {};
        bool stop = false;
        for (int q = 0; q < 24 && !stop; q++) {
            const bool rc = q >= 6 && q < 18;
            const bool abba = schedule[q] == '0';
            const char *stage = q < 6 ? "rr_pre" : q < 18 ? "rc" : "rr_post";
            double event_ms[4], enqueue_ms[4], wall_ms[4];
            for (int b = 0; b < 4; b++) {
                need(ms(clock_start, Clock::now()) < 39000, "native worker deadline");
                const bool label_b = abba ? (b == 1 || b == 2) : (b == 0 || b == 3);
                const int mode = rc && label_b ? 1 : 0;
                auto start = Clock::now();
                ck(cuEventRecord(begin, stream));
                for (unsigned j = 0; j < 256; j++) launch(mode, j%copies);
                ck(cuEventRecord(end, stream));
                auto enqueued = Clock::now();
                ck(cuEventSynchronize(end));
                auto done = Clock::now();
                float elapsed = 0;
                ck(cuEventElapsedTime(&elapsed, begin, end));
                need(std::isfinite(elapsed) && elapsed >= .25f && elapsed <= 20.f, "batch timer bound");
                event_ms[b] = elapsed;
                enqueue_ms[b] = ms(start, enqueued);
                wall_ms[b] = ms(start, done);
                total_event += elapsed/1000.;
                need(total_event <= 30, "event-time budget");
            }
            std::printf("{\"kind\":\"quartet\",\"stage\":\"%s\",\"orientation\":\"%s\","
                        "\"iterations\":256,\"event_ms\":[%.9g,%.9g,%.9g,%.9g],"
                        "\"enqueue_ms\":[%.9g,%.9g,%.9g,%.9g],"
                        "\"wall_ms\":[%.9g,%.9g,%.9g,%.9g]}\n",
                        stage, abba ? "ABBA" : "BAAB",
                        event_ms[0],event_ms[1],event_ms[2],event_ms[3],
                        enqueue_ms[0],enqueue_ms[1],enqueue_ms[2],enqueue_ms[3],
                        wall_ms[0],wall_ms[1],wall_ms[2],wall_ms[3]);
            std::fflush(stdout);
            const double outer = (std::log(event_ms[0])+std::log(event_ms[3]))/2;
            const double inner = (std::log(event_ms[1])+std::log(event_ms[2]))/2;
            const double gain = -std::expm1(-(abba ? outer-inner : inner-outer));
            if (!rc && std::abs(gain) > .02) {
                std::puts("{\"kind\":\"stop\",\"decision\":\"INVALID_NOISE\"}");
                stop = true;
            }
            if (rc && q < 10) rc_first[q-6] = gain;
            if (q == 9 && std::all_of(rc_first, rc_first+4, [](double v) {return v <= -.03;})) {
                std::puts("{\"kind\":\"stop\",\"decision\":\"STOP_FUTILITY\"}");
                stop = true;
            }
        }
        std::printf("{\"kind\":\"end\",\"launch_calls\":%u,\"event_seconds\":%.9g}\n",
                    launches, total_event);
        result = 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
    }
    // Any cleanup error invalidates the process; no success after a failed release.
    if (stream && cuStreamSynchronize(stream) != CUDA_SUCCESS) result = 1;
    if (y && cuMemFree(y) != CUDA_SUCCESS) result = 1;
    if (x && cuMemFree(x) != CUDA_SUCCESS) result = 1;
    if (weights && cuMemFree(weights) != CUDA_SUCCESS) result = 1;
    if (begin && cuEventDestroy(begin) != CUDA_SUCCESS) result = 1;
    if (end && cuEventDestroy(end) != CUDA_SUCCESS) result = 1;
    if (stream && cuStreamDestroy(stream) != CUDA_SUCCESS) result = 1;
    for (auto module : modules) if (module && cuModuleUnload(module) != CUDA_SUCCESS) result = 1;
    if (context && cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) result = 1;
    return result;
}
