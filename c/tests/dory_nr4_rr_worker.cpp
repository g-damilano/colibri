// Reference-only conditioning diagnostic. Never loads a candidate module.
#include <cuda.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <stdexcept>
#include <chrono>
#include <algorithm>
#include "dory_nr4_rr_contract.h"

static void need(bool pass, const char *reason) {
    if (!pass) throw std::runtime_error(reason);
}
static void ck(CUresult code) {
    if (code != CUDA_SUCCESS) {
        const char *message = nullptr;
        cuGetErrorString(code, &message);
        throw std::runtime_error(message ? message : "CUDA driver failure");
    }
}
static std::vector<unsigned char> read_exact(const char *path, size_t count) {
    FILE *file = nullptr;
    need(!fopen_s(&file,path,"rb") && file != nullptr,"input open");
    std::vector<unsigned char> data(count);
    bool ok = std::fread(data.data(),1,count,file) == count && std::fgetc(file) == EOF;
    if (std::fclose(file)) ok = false;
    need(ok,"input length/read/close");
    return data;
}
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
int main(int argc, char **argv) {
    if (!nr4_rr_entry(argc,argv)) return 2; // before files/CUDA
    const unsigned warmup = (unsigned)nr4_rr_warmup(argv[3]);
    CUcontext context = nullptr;
    CUdevice device = 0;
    CUmodule module = nullptr;
    CUstream stream = nullptr;
    CUevent begin = nullptr, end = nullptr;
    CUdeviceptr weights = 0, x = 0, y = 0, tab = 0;
    int result = 1;
    try {
        const auto start_clock = Clock::now();
        const size_t wn = 15052800, xn = 28672, yn = 10240;
        auto w = read_exact(argv[5],wn), a = read_exact(argv[6],xn);
        auto schedule = read_exact(argv[7],12), retained = read_exact(argv[8],2*yn);
        need(nr4_rr_schedule(schedule.data(),schedule.size()),"reference schedule");
        ck(cuInit(0));
        ck(cuDeviceGet(&device,0));
        CUuuid uuid;
        ck(cuDeviceGetUuid(&uuid,device));
        const unsigned char expected[16] = {0xe3,0xbe,0xd6,0x7b,0xbc,0x9d,0x6e,0xc0,
                                            0x37,0xab,0xb5,0x37,0x8f,0x81,0x68,0x1a};
        need(!std::memcmp(uuid.bytes,expected,16),"device UUID");
        int major = 0, minor = 0, cap = 0, l2 = 0;
        ck(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device));
        ck(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device));
        ck(cuDeviceGetAttribute(&cap,CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,device));
        ck(cuDeviceGetAttribute(&l2,CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,device));
        need(major == 12 && minor == 0 && cap == 101376 && l2 > 0,"device CC/cap/L2");
        const size_t copies = nr4_rr_copies((size_t)l2);
        need(copies != 0,"reference allocation budget");
        ck(cuDevicePrimaryCtxRetain(&context,device));
        ck(cuCtxSetCurrent(context));
        ck(cuModuleLoad(&module,argv[4])); // sole module path in ABI
        CUfunction kernel = {};
        ck(cuModuleGetFunction(&kernel,module,"_Z18bd_gemv_f_packed_kILi1ELi114EEvPfPKfPKjS4_iiiiii"));
        int registers = 0, local = 0, shared_static = 0, binary = 0;
        ck(cuFuncGetAttribute(&registers,CU_FUNC_ATTRIBUTE_NUM_REGS,kernel));
        ck(cuFuncGetAttribute(&local,CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,kernel));
        ck(cuFuncGetAttribute(&shared_static,CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,kernel));
        ck(cuFuncGetAttribute(&binary,CU_FUNC_ATTRIBUTE_BINARY_VERSION,kernel));
        need(registers == 46 && local == 0 && shared_static == 0 && binary == 120,
             "reference function resources/binary");
        ck(cuFuncSetAttribute(kernel,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,cap));
        ck(cuStreamCreate(&stream,CU_STREAM_DEFAULT));
        ck(cuEventCreate(&begin,CU_EVENT_DEFAULT));
        ck(cuEventCreate(&end,CU_EVENT_DEFAULT));
        ck(cuMemAlloc(&weights,copies*wn));
        ck(cuMemAlloc(&x,xn));
        // Preserve old N1 footprint;second output-sized slot is an unwritten guard.
        ck(cuMemAlloc(&y,2*yn));
        for (size_t j = 0; j < copies; j++) ck(cuMemcpyHtoD(weights+j*wn,w.data(),wn));
        ck(cuMemcpyHtoD(x,a.data(),xn));
        unsigned launches = 0;
        int fmt = 114, I = 7168, O = 2560, rw = 1470, S = 1, nr = 1;
        auto deadline = [&]() {
            need(ms(start_clock,Clock::now()) < 39000,"reference native deadline");
        };
        auto launch = [&](size_t copy) {
            need(++launches <= 1+warmup+12288,"reference launch budget");
            CUdeviceptr wd = weights+copy*wn;
            void *args[] = {&y,&x,&wd,&tab,&fmt,&I,&O,&rw,&S,&nr};
            ck(cuLaunchKernel(kernel,320,1,1,256,1,1,32272,stream,args,nullptr));
        };
        deadline();
        ck(cuMemsetD8(y,255,2*yn));
        launch(0);
        ck(cuStreamSynchronize(stream));
        std::vector<float> outputs(yn/4);
        std::vector<unsigned char> guard(yn);
        ck(cuMemcpyDtoH(outputs.data(),y,yn));
        ck(cuMemcpyDtoH(guard.data(),y+yn,yn));
        for (float v : outputs) need(std::isfinite(v),"nonfinite/unwritten reference output");
        need(std::all_of(guard.begin(),guard.end(),[](unsigned char v){return v == 255;}),
             "reference output guard overwritten");
        need(!std::memcmp(outputs.data(),retained.data(),yn),"retained reference parity");
        FILE *out = nullptr;
        need(!fopen_s(&out,argv[9],"wb") && out != nullptr,"reference output open");
        bool ok = std::fwrite(outputs.data(),1,yn,out) == yn;
        if (std::fclose(out)) ok = false;
        need(ok,"reference output write/close");
        const char *condition = warmup == 64 ? "short" : "sustained";
        std::printf("{\"kind\":\"identity\",\"worker_id\":\"%s\",\"condition\":\"%s\","
                    "\"module\":\"reference\",\"module_count\":1,\"device\":0,"
                    "\"uuid\":\"e3bed67bbc9d6ec037abb5378f81681a\",\"cc\":120,\"cap\":%d,"
                    "\"l2_bytes\":%d,\"copies\":%zu,\"owned_bytes\":%zu,"
                    "\"runtime_nr\":1,\"template_nr\":1,\"shared\":32272,\"grid\":[320,1],"
                    "\"threads\":256,\"registers\":46,\"local_bytes\":0,\"static_shared_bytes\":0,"
                    "\"binary_version\":120,\"correctness_bitwise_equal\":true,\"guard_unchanged\":true}\n",
                    argv[3],condition,cap,l2,copies,copies*wn+xn+2*yn);
        std::fflush(stdout);
        struct Span { double event, enqueue, wall; };
        auto batch = [&](unsigned count, bool warming) {
            deadline();
            auto before = Clock::now();
            ck(cuEventRecord(begin,stream));
            for (unsigned j = 0; j < count; j++) launch(j%copies);
            ck(cuEventRecord(end,stream));
            auto submitted = Clock::now();
            ck(cuEventSynchronize(end));
            auto done = Clock::now();
            float elapsed = 0;
            ck(cuEventElapsedTime(&elapsed,begin,end));
            need(std::isfinite(elapsed) && elapsed > 0 && elapsed <= 20.f &&
                 (warming || elapsed >= .25f),"reference batch timer bound");
            deadline();
            return Span{elapsed,ms(before,submitted),ms(before,done)};
        };
        double warm_ms = 0, timed_ms = 0;
        unsigned chunks = 0;
        for (unsigned j = 0; j < warmup; j += 256) {
            unsigned count = std::min(256u,warmup-j);
            auto span = batch(count,true);
            warm_ms += span.event;
            ++chunks;
            need(warm_ms <= (warmup == 64 ? 20. : 320.),"reference warmup event budget");
            std::printf("{\"kind\":\"warmup\",\"module\":\"reference\",\"chunk\":%u,"
                        "\"launches\":%u,\"event_ms\":%.9g,\"enqueue_ms\":%.9g,\"wall_ms\":%.9g}\n",
                        chunks,count,span.event,span.enqueue,span.wall);
            std::fflush(stdout);
        }
        for (int q = 0; q < 12; q++) {
            Span spans[4];
            for (auto &span : spans) {
                span = batch(256,false);
                timed_ms += span.event;
                need(timed_ms <= 960.,"reference measured event budget");
            }
            std::printf("{\"kind\":\"quartet\",\"module\":\"reference\",\"epoch\":\"%s\","
                        "\"orientation\":\"%s\",\"iterations\":256,"
                        "\"event_ms\":[%.9g,%.9g,%.9g,%.9g],"
                        "\"enqueue_ms\":[%.9g,%.9g,%.9g,%.9g],"
                        "\"wall_ms\":[%.9g,%.9g,%.9g,%.9g]}\n",
                        q < 6 ? "early" : "late",schedule[q] == '0' ? "ABBA" : "BAAB",
                        spans[0].event,spans[1].event,spans[2].event,spans[3].event,
                        spans[0].enqueue,spans[1].enqueue,spans[2].enqueue,spans[3].enqueue,
                        spans[0].wall,spans[1].wall,spans[2].wall,spans[3].wall);
            std::fflush(stdout);
            // Noise is a retained response in this distinct diagnostic,never admission.
        }
        std::printf("{\"kind\":\"end\",\"module\":\"reference\",\"launch_calls\":%u,"
                    "\"timed_candidate_launches\":0,\"warmup_event_seconds\":%.9g,"
                    "\"measured_event_seconds\":%.9g}\n",launches,warm_ms/1000.,timed_ms/1000.);
        result = 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr,"FAIL: %s\n",error.what());
    }
    if (stream && cuStreamSynchronize(stream) != CUDA_SUCCESS) result = 1;
    if (y && cuMemFree(y) != CUDA_SUCCESS) result = 1;
    if (x && cuMemFree(x) != CUDA_SUCCESS) result = 1;
    if (weights && cuMemFree(weights) != CUDA_SUCCESS) result = 1;
    if (begin && cuEventDestroy(begin) != CUDA_SUCCESS) result = 1;
    if (end && cuEventDestroy(end) != CUDA_SUCCESS) result = 1;
    if (stream && cuStreamDestroy(stream) != CUDA_SUCCESS) result = 1;
    if (module && cuModuleUnload(module) != CUDA_SUCCESS) result = 1;
    if (context && cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) result = 1;
    return result;
}
