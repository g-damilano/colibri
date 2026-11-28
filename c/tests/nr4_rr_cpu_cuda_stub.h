// Test-only extension of the retained CUDA stub;no real CUDA library linked.
#pragma once
#include <cstring>
#define cuLaunchKernel nr4_rr_old_launch
#define cuModuleLoad nr4_rr_old_load
#define cuEventElapsedTime nr4_rr_old_time
#define cuDeviceGetAttribute nr4_rr_old_attribute
#include "nr4_g2_cpu_cuda_stub.h"
#undef cuLaunchKernel
#undef cuModuleLoad
#undef cuEventElapsedTime
#undef cuDeviceGetAttribute
static const unsigned char *rr_expected = nullptr;
static unsigned rr_module_loads = 0;
static CUresult cuModuleLoad(CUmodule *p,const char *path) {
    ++rr_module_loads;
    return nr4_rr_old_load(p,path);
}
static CUresult cuLaunchKernel(CUfunction f,unsigned a,unsigned b,unsigned c,unsigned d,unsigned e,
                               unsigned g,unsigned h,CUstream stream,void **args,void **extra) {
    auto result = nr4_rr_old_launch(f,a,b,c,d,e,g,h,stream,args,extra);
    if (launch_count == 1 && stub_mode() != 6 && rr_expected) {
        unsigned char *y = (unsigned char *)*(CUdeviceptr *)args[0];
        std::memcpy(y,rr_expected,10240);
        if (stub_mode() == 5) y[0] ^= 1;
        if (stub_mode() == 11) y[10240] = 0;
    }
    return result;
}
static CUresult cuEventElapsedTime(float *p,CUevent a,CUevent b) {
    auto result = nr4_rr_old_time(p,a,b);
    if (stub_mode() == 12) *p = 21.f;
    if (stub_mode() == 13) *p = 0.f;
    return result;
}
static CUresult cuDeviceGetAttribute(int *p,int attr,CUdevice device) {
    auto result = nr4_rr_old_attribute(p,attr,device);
    if (attr == CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE && stub_mode() == 15) *p = 0;
    if (attr == CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE && stub_mode() == 16) *p = 268435456;
    return result;
}
