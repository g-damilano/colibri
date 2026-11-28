// CPU-only test header. Never included by the real driver build.
#pragma once
#include <cstdlib>
#include <cstring>
#include <thread>
#include <chrono>
typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUstream;
typedef void *CUevent;
typedef unsigned long long CUdeviceptr;
struct CUuuid { char bytes[16]; };
enum {
    CUDA_SUCCESS=0, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, CU_FUNC_ATTRIBUTE_NUM_REGS,
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_BINARY_VERSION, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
};
const int CU_STREAM_DEFAULT=0, CU_EVENT_DEFAULT=0;
struct StubFunction { int mode, nr, fmt; };
typedef StubFunction *CUfunction;
static StubFunction functions[2];
static unsigned launch_count=0, event_count=0, init_count=0, cleanup_count=0;
static int stub_mode() {
    char *v=nullptr;
    size_t n=0;
    if (_dupenv_s(&v,&n,"NR4_CPU_STUB_MODE")) return 0;
    const int result=v?std::atoi(v):0;
    std::free(v);
    return result;
}
static CUresult cuGetErrorString(CUresult, const char **p) { *p="CPU stub failure"; return 0; }
static CUresult cuInit(unsigned) {
    ++init_count;
    if (stub_mode()==10) std::this_thread::sleep_for(std::chrono::seconds(3));
    return stub_mode()==9 ? 9 : 0;
}
static CUresult cuDeviceGet(CUdevice *p, int n) { *p=n; return 0; }
static CUresult cuDeviceGetUuid(CUuuid *p, CUdevice) {
    const unsigned char b[16]={0xe3,0xbe,0xd6,0x7b,0xbc,0x9d,0x6e,0xc0,
                              0x37,0xab,0xb5,0x37,0x8f,0x81,0x68,0x1a};
    std::memcpy(p->bytes,b,16);
    if (stub_mode()==8) p->bytes[0]=0;
    return 0;
}
static CUresult cuDeviceGetAttribute(int *p,int attr,CUdevice) {
    *p=attr==CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR?12:
       attr==CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR?0:
       attr==CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN?101376:67108864;
    return 0;
}
static CUresult cuDevicePrimaryCtxRetain(CUcontext *p,CUdevice) { *p=(void *)1; return 0; }
static CUresult cuCtxSetCurrent(CUcontext) { return 0; }
static CUresult cuModuleLoad(CUmodule *p,const char *path) {
    *p=(void *)(size_t)(std::strstr(path,"candidate")?2:1); return 0;
}
static CUresult cuModuleGetFunction(CUfunction *p,CUmodule m,const char *symbol) {
    int mode=(int)(size_t)m-1;
    auto &f=functions[mode];
    f={mode,std::strstr(symbol,"ILi1E")?1:4,std::strstr(symbol,"Li113E")?113:114};
    *p=&f; return 0;
}
static CUresult cuFuncGetAttribute(int *p,int attr,CUfunction f) {
    *p=attr==CU_FUNC_ATTRIBUTE_NUM_REGS?
        (f->nr==1?(f->fmt==113?48:46):(f->mode==0?(f->fmt==113?76:79):(f->fmt==113?78:80))):
        attr==CU_FUNC_ATTRIBUTE_BINARY_VERSION?120:0;
    if (stub_mode()==7 && attr==CU_FUNC_ATTRIBUTE_NUM_REGS) ++*p;
    return 0;
}
static CUresult cuFuncSetAttribute(CUfunction,int,int) { return 0; }
static CUresult cuStreamCreate(CUstream *p,unsigned) { *p=(void *)1; return 0; }
static CUresult cuEventCreate(CUevent *p,unsigned) { *p=(void *)1; return 0; }
static CUresult cuMemAlloc(CUdeviceptr *p,size_t n) { *p=(CUdeviceptr)std::malloc(n); return *p?0:1; }
static CUresult cuMemcpyHtoD(CUdeviceptr p,const void *s,size_t n) {
    std::memcpy((void *)p,s,n); return 0;
}
static CUresult cuMemsetD8(CUdeviceptr p,unsigned char v,size_t n) {
    std::memset((void *)p,v,n); return 0;
}
static CUresult cuLaunchKernel(CUfunction f,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,
                               unsigned,CUstream,void **args,void **) {
    ++launch_count;
    if (launch_count<=2 && stub_mode()!=6) {
        float *y=(float *)*(CUdeviceptr *)args[0];
        const int O=*(int *)args[6], S=*(int *)args[8];
        for (int j=0;j<O*S;j++) y[j]=stub_mode()==5 && f->mode?2.f:1.f;
    }
    return 0;
}
static CUresult cuStreamSynchronize(CUstream) { return 0; }
static CUresult cuMemcpyDtoH(void *p,CUdeviceptr s,size_t n) {
    std::memcpy(p,(void *)s,n); return 0;
}
static CUresult cuEventRecord(CUevent,CUstream) { return 0; }
static CUresult cuEventSynchronize(CUevent) { return 0; }
static CUresult cuEventElapsedTime(float *p,CUevent,CUevent) {
    unsigned b=event_count++;
    *p=2.f;
    if (stub_mode()==1) *p=.1f;
    if (stub_mode()==2 && b%4==1) *p=3.f;
    return 0;
}
static CUresult cuMemFree(CUdeviceptr p) { ++cleanup_count;std::free((void *)p);return 0; }
static CUresult cuEventDestroy(CUevent) { ++cleanup_count;return 0; }
static CUresult cuStreamDestroy(CUstream) { ++cleanup_count;return 0; }
static CUresult cuModuleUnload(CUmodule) { ++cleanup_count;return 0; }
static CUresult cuDevicePrimaryCtxRelease(CUdevice) { ++cleanup_count;return stub_mode()==4?1:0; }
