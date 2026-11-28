/* Standalone diagnostic plugin, never linked into inference binaries.
 * Original OpenCode / OpenAI GPT-6.1 Sol implementation against public CUPTI
 * activity APIs. SDK/binaries remain private; NVIDIA licence applies to SDK.
 * Concurrent-kernel activity preserves concurrency (KERNEL activity does not).
 */
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <mutex>
#include <atomic>
#include <malloc.h>

static FILE *output;
static std::mutex lock;
static std::atomic<unsigned long long> dropped{0}, errors{0}, records{0};
static CUpti_ActivityKind kinds[]={CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
    CUPTI_ACTIVITY_KIND_RUNTIME,CUPTI_ACTIVITY_KIND_DRIVER,CUPTI_ACTIVITY_KIND_MEMCPY};

static int check(CUptiResult r,const char *where) {
    if(r==CUPTI_SUCCESS)return 1;
    const char *name=nullptr;cuptiGetResultString(r,&name);
    std::fprintf(stderr,"CUPTI %s failed: %s (%d)\n",where,name?name:"unknown",(int)r);
    errors++;return 0;
}
static void quoted(const char *s) {
    std::fputc('"',output);
    for(;s && *s;s++) {
        unsigned char c=(unsigned char)*s;
        if(c=='"' || c=='\\')std::fputc('\\',output);
        if(c<32)std::fprintf(output,"\\u%04x",(unsigned)c);
        else std::fputc(c,output);
    }
    std::fputc('"',output);
}
static void CUPTIAPI request(uint8_t **buffer,size_t *size,size_t *max_records) {
    *size=8*1024*1024;
    *buffer=(uint8_t *)_aligned_malloc(*size,16);
    *max_records=0;
    if(!*buffer) {errors++;*size=0;}
}
static void CUPTIAPI complete(CUcontext context,uint32_t stream,uint8_t *buffer,size_t size,size_t valid) {
    (void)size;
    std::lock_guard<std::mutex> guard(lock);
    CUpti_Activity *record=nullptr;
    for(;;) {
        CUptiResult r=cuptiActivityGetNextRecord(buffer,valid,&record);
        if(r==CUPTI_ERROR_MAX_LIMIT_REACHED)break;
        if(!check(r,"next record"))break;
        if(!output) {errors++;break;}
        records++;
        if(record->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto *k=(CUpti_ActivityKernel11 *)record;
            std::fprintf(output,"{\"type\":\"kernel\",\"start\":%llu,\"end\":%llu,\"correlation\":%u,\"stream\":%u,\"name\":",
                (unsigned long long)k->start,(unsigned long long)k->end,k->correlationId,k->streamId);
            quoted(k->name);
            std::fprintf(output,",\"grid\":[%d,%d,%d],\"block\":[%d,%d,%d],\"registers\":%u,\"dynamic_shared\":%d,\"local_bytes_per_thread\":%u}\n",
                k->gridX,k->gridY,k->gridZ,k->blockX,k->blockY,k->blockZ,(unsigned)k->registersPerThread,
                k->dynamicSharedMemory,k->localMemoryPerThread);
        } else if(record->kind==CUPTI_ACTIVITY_KIND_RUNTIME || record->kind==CUPTI_ACTIVITY_KIND_DRIVER) {
            auto *a=(CUpti_ActivityAPI *)record;const char *name=nullptr;
            check(cuptiGetCallbackName(record->kind==CUPTI_ACTIVITY_KIND_RUNTIME?CUPTI_CB_DOMAIN_RUNTIME_API:
                CUPTI_CB_DOMAIN_DRIVER_API,a->cbid,&name),"API name");
            std::fprintf(output,"{\"type\":\"%s\",\"start\":%llu,\"end\":%llu,\"correlation\":%u,\"thread\":%u,\"result\":%u,\"name\":",
                record->kind==CUPTI_ACTIVITY_KIND_RUNTIME?"runtime":"driver",(unsigned long long)a->start,
                (unsigned long long)a->end,a->correlationId,a->threadId,a->returnValue);
            quoted(name);std::fputs("}\n",output);
        } else if(record->kind==CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto *m=(CUpti_ActivityMemcpy6 *)record;
            std::fprintf(output,"{\"type\":\"memcpy\",\"start\":%llu,\"end\":%llu,\"bytes\":%llu,\"stream\":%u,\"correlation\":%u}\n",
                (unsigned long long)m->start,(unsigned long long)m->end,(unsigned long long)m->bytes,m->streamId,m->correlationId);
        }
    }
    size_t lost=0;
    if(check(cuptiActivityGetNumDroppedRecords(context,stream,&lost),"dropped records"))dropped+=lost;
    _aligned_free(buffer);
}
extern "C" __declspec(dllexport) int dory_activity_start(const char *path) {
    if(output || !path)return 0;
    if(fopen_s(&output,path,"wb") || !output)return 0;
    if(!check(cuptiActivityRegisterCallbacks(request,complete),"register callbacks"))return 0;
    for(auto kind:kinds)if(!check(cuptiActivityEnable(kind),"enable activity"))return 0;
    uint64_t stamp=0;
    if(!check(cuptiGetTimestamp(&stamp),"start timestamp"))return 0;
    std::fprintf(output,"{\"type\":\"begin\",\"timestamp\":%llu}\n",(unsigned long long)stamp);
    return 1;
}
extern "C" __declspec(dllexport) int dory_activity_stop(void) {
    if(!output)return 0;
    uint64_t stamp=0;check(cuptiGetTimestamp(&stamp),"end timestamp");
    for(auto kind:kinds)check(cuptiActivityDisable(kind),"disable activity");
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED),"flush");
    std::lock_guard<std::mutex> guard(lock);
    std::fprintf(output,"{\"type\":\"end\",\"timestamp\":%llu,\"records\":%llu,\"dropped\":%llu,\"errors\":%llu}\n",
        (unsigned long long)stamp,records.load(),dropped.load(),errors.load());
    int io_failed=std::ferror(output);
    int close_failed=std::fclose(output);output=nullptr;
    return !io_failed && !close_failed && !dropped.load() && !errors.load();
}
