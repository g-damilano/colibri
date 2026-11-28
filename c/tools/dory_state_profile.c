/* Read-only allocation/state-initialization diagnostic. No inference or model
 * rewriting. Link to the existing CUDA loader and retained private backend. */
#ifndef COLI_CUDA
#error "state profiling requires CUDA"
#endif
#include <errno.h>
#include <omp.h>
#ifdef _WIN32
#include <windows.h>
#endif
#include "dory.h"

static double dsp_now(void) {
#ifdef _WIN32
    LARGE_INTEGER now;
    static LARGE_INTEGER frequency;
    if(!frequency.QuadPart)QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart/(double)frequency.QuadPart;
#else
    return omp_get_wtime();
#endif
}
static int dsp_int(const char *text,int maximum) {
    char *end=NULL;errno=0;long n=strtol(text,&end,10);
    return errno || !*text || *end || n<1 || n>maximum ? -1:(int)n;
}
int main(int argc,char **argv) {
    if(argc!=6) {
        fprintf(stderr,"usage: dory_state_profile MODEL LOOPS CACHE CONTEXT REPEATS\n");
        return 2;
    }
    int loops=dsp_int(argv[2],4),context=dsp_int(argv[4],INT_MAX),repeats=dsp_int(argv[5],64);
    if(loops<0 || context<0 || repeats<0)return 2;
    DoryModel *m=(DoryModel *)calloc(1,sizeof *m);
    DoryState state={0};int rc=1;
    if(!m)return 1;
    if(dory_model_load(m,argv[1],loops,argv[3]) || dory_cuda_enable(m,0))goto done;
    if(!m->cuda_resident) {dory_fail(m,"state diagnostic requires resident CUDA; no fallback");goto done;}
    if(context>m->max_context) {dory_fail(m,"state diagnostic context exceeds metadata");goto done;}
    size_t scale_bytes=(size_t)m->vocab*4;
    for(int p=0;p<m->layers;p++) {
        size_t width=m->pattern[p]=='-'?(size_t)m->f:(size_t)m->nh*m->hd;
        scale_bytes+=((size_t)m->d+2*width)*4;
    }
    printf("{\"kind\":\"metadata\",\"loops\":%d,\"cache\":\"%s\",\"context\":%d,"
           "\"physical_layers\":%d,\"virtual_layers\":%d,\"scale_payload_bytes\":%zu,"
           "\"separate_scale_allocations\":%d,\"rope_allocations\":2}\n",
           loops,argv[3],context,m->layers,m->virtual_layers,scale_bytes,3*m->layers+1);
    for(int i=0;i<repeats;i++) {
        CcStats before={0},after={0},freed={0};cc_stats(&before);
        size_t free_before=0,free_live=0,free_after=0,total=0,tensors=0,weights=0;
        if(!coli_cuda_mem_info(m->cuda_device,&free_before,&total))goto done;
        double start=dsp_now();
        if(dory_state_init(&state,m,context,8))goto done;
        double init=dsp_now()-start;
        cc_stats(&after);dory_device_weight_stats(m,&tensors,&weights);
        if(!coli_cuda_mem_info(m->cuda_device,&free_live,&total))goto done;
        size_t kv=dory_device_kv_bytes(&state);
        start=dsp_now();dory_state_free(&state);double release=dsp_now()-start;
        cc_stats(&freed);
        if(!coli_cuda_mem_info(m->cuda_device,&free_after,&total))goto done;
        if(freed.dev_bytes!=before.dev_bytes) {dory_fail(m,"state diagnostic live-buffer leak");goto done;}
        printf("{\"kind\":\"state\",\"repeat\":%d,\"first_weight_upload\":%s,"
               "\"init_seconds\":%.9g,\"free_seconds\":%.9g,\"chain_live_bytes\":%zu,"
               "\"kv_bytes\":%zu,\"parameter_h2d_bytes\":%llu,\"init_waits\":%llu,"
               "\"gpu_tensor_count\":%zu,\"gpu_tensor_bytes\":%zu,"
               "\"gpu_weight_arena\":%s,\"gpu_weight_arena_bytes\":%zu,"
               "\"free_before_bytes\":%zu,\"free_live_bytes\":%zu,\"free_after_bytes\":%zu}\n",
               i,i?"false":"true",init,release,after.dev_bytes-before.dev_bytes,kv,
               after.bytes_up-before.bytes_up,after.waits-before.waits,
               tensors,weights,m->cuda_weight_arena_ready?"true":"false",m->cuda_weight_arena_bytes,
               free_before,free_live,free_after);
        fflush(stdout);
    }
    /* Existing backend probes estimate per-allocation charging after state
     * timing, not during it. Only small immutable scales are probed here.
     * This is not a complete admission/physical-residency measurement. */
    size_t scale_footprint=coli_cuda_alloc_footprint((size_t)m->vocab*4);
    for(int p=0;p<m->layers;p++) {
        size_t width=m->pattern[p]=='-'?(size_t)m->f:(size_t)m->nh*m->hd;
        scale_footprint+=coli_cuda_alloc_footprint((size_t)m->d*4)+
                         2*coli_cuda_alloc_footprint(width*4);
    }
    size_t pooled=coli_cuda_alloc_footprint(scale_bytes);
    printf("{\"kind\":\"scale_footprint\",\"logical_bytes\":%zu,"
           "\"separate_backend_estimate_bytes\":%zu,\"pooled_backend_estimate_bytes\":%zu,"
           "\"method\":\"existing allocator probes after timing; estimates, not full residency or TTFT\"}\n",
           scale_bytes,scale_footprint,pooled);
    rc=0;
done:
    if(rc)fprintf(stderr,"dory_state_profile: %s\n",m->err);
    dory_state_free(&state);dory_model_free(m);free(m);
    return rc;
}
