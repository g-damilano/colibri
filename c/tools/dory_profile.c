/* Read-only profiling harness for the validated token-at-a-time implementation.
 * Build separately; never changes the installed engine or GPU backend. */
#ifndef COLI_CUDA
#error "dory-profile requires CUDA=1, or CUDA_DLL=1 on Windows"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <omp.h>
#ifdef _WIN32
#include <windows.h>
#endif
#include "backend_cuda.h"

typedef struct {
    uint64_t calls, upload_bytes, download_bytes, matrix_bytes;
    double seconds;
} MatvecProfile;
static MatvecProfile profile;
static double profile_now(void) {
#ifdef _WIN32
    static LARGE_INTEGER frequency;
    LARGE_INTEGER counter;
    if (!frequency.QuadPart) QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)frequency.QuadPart;
#else
    return omp_get_wtime();
#endif
}

static int measured_matmul(ColiCudaTensor **tensor, float *y, const float *x,
                          const void *w, const float *scales, int fmt,
                          int S, int I, int O, int device, int gs) {
    double start = profile_now();
    int ok = coli_cuda_matmul(tensor, y, x, w, scales, fmt, S, I, O, device, gs);
    profile.seconds += profile_now() - start;
    profile.calls++;
    profile.upload_bytes += (uint64_t)S * I * sizeof(float);
    profile.download_bytes += (uint64_t)S * O * sizeof(float);
    return ok;
}

#define coli_cuda_matmul measured_matmul
#include "dory.h"
#undef coli_cuda_matmul

static uint64_t forward_matrix_bytes(const DoryModel *m) {
    uint64_t bytes = m->output.t->nbytes;
    for (int v = 0; v < m->virtual_layers; v++) {
        const DoryLayer *l = &m->layer[dory_physical(m, v)];
        const DoryWeight *ws[] = {&l->q, &l->k, &l->v, &l->gate, &l->out, &l->up, &l->down};
        for (int j = 0; j < 7; j++) if (ws[j]->t) bytes += ws[j]->t->nbytes;
    }
    return bytes;
}

int main(int argc, char **argv) {
    if (argc != 6 && (argc != 7 || (strcmp(argv[6], "--final-logits") && strcmp(argv[6],"--prefill")))) {
        fprintf(stderr, "usage: dory_profile MODEL.gguf LOOPS CACHE CONTEXT TOKENS [--final-logits|--prefill]\n");
        return 2;
    }
    int loops = atoi(argv[2]), context = atoi(argv[4]), tokens = atoi(argv[5]);
    int final_only = argc == 7;
    int prefill=argc==7 && !strcmp(argv[6],"--prefill");
    if (loops < 1 || loops > 4 || tokens < 1 || context < tokens + 1) return 2;
    DoryModel *m = (DoryModel *)calloc(1, sizeof *m);
    DoryState state = {0};
    int *prompt=NULL;
#ifdef _WIN32
    int (*activity_stop)(void)=NULL;
    int activity_active=0;
#endif
    int rc = 1;
    if (!m) return 1;
    double start = profile_now();
    if (dory_model_load(m, argv[1], loops, argv[3]) ||
            dory_cuda_enable(m, 0) || dory_state_init(&state, m, context, 8)) goto done;
    double load_seconds = profile_now() - start;
    start = profile_now();
    if (dory_forward(&state, 1)) goto done;
    double cold_forward_seconds = profile_now() - start;
#ifdef _WIN32
    /* Standalone diagnostic plugin: absent from inference binaries and default
     * profiling runs. Begin after load/warmup; stop only after completed logits. */
    const char *activity_dll=getenv("DORY_ACTIVITY_DLL");
    if(activity_dll) {
        HMODULE activity=LoadLibraryExA(activity_dll,NULL,LOAD_WITH_ALTERED_SEARCH_PATH);
        int (*activity_start)(const char *)=NULL;
        FARPROC start_symbol=activity?GetProcAddress(activity,"dory_activity_start"):NULL;
        FARPROC stop_symbol=activity?GetProcAddress(activity,"dory_activity_stop"):NULL;
        _Static_assert(sizeof start_symbol==sizeof activity_start,"Windows function-pointer size");
        _Static_assert(sizeof stop_symbol==sizeof activity_stop,"Windows function-pointer size");
        memcpy(&activity_start,&start_symbol,sizeof activity_start);
        memcpy(&activity_stop,&stop_symbol,sizeof activity_stop);
        const char *output=getenv("DORY_ACTIVITY_OUT");
        if(!activity_start || !activity_stop || !output || !activity_start(output)) {
            dory_fail(m,"CUPTI activity probe initialization failed");goto done;
        }
        activity_active=1; /* keep module loaded until process exit */
    }
#endif
    size_t tensor_count = 0, tensor_bytes = 0;
    coli_cuda_stats(0, &tensor_count, &tensor_bytes);
    profile = (MatvecProfile){0};
    CcStats chain_before={0},chain_after={0};
    cc_stats(&chain_before);
    uint64_t matvecs_before=m->cuda_matvecs;
    CcDoryTiming timing_before={0};
    if(state.device)timing_before=state.device->timed;
    if(prefill) {
        prompt=(int *)malloc((size_t)tokens*sizeof(int));
        if(!prompt)goto done;
        for(int i=0;i<tokens;i++)prompt[i]=(42+17*i)%m->vocab;
    }
    double min_s = 1e30, max_s = 0, total_s = 0;
    for (int i = 0; i < tokens; i++) {
        /* Teacher-forced synthetic fixture, exactly the same token sequence
         * for every implementation: one warmup token then 42,59,76,... */
        int token = (42 + 17 * i) % m->vocab;
        start = profile_now();
        if (prefill ? dory_prefill(&state,prompt,tokens) :
            dory_forward_logits(&state, token, !final_only || i == tokens - 1)) goto done;
        double elapsed = profile_now() - start;
        total_s += elapsed;
        if (elapsed < min_s) min_s = elapsed;
        if (elapsed > max_s) max_s = elapsed;
        if(prefill)break;
    }
#ifdef _WIN32
    if(activity_active) {
        activity_active=0;
        if(!activity_stop()) {dory_fail(m,"CUPTI activity probe lost records/failed");goto done;}
    }
#endif
    cc_stats(&chain_after);
    if(m->cuda_resident) {
        profile.calls=m->cuda_matvecs-matvecs_before;
        profile.upload_bytes=chain_after.bytes_up-chain_before.bytes_up;
        profile.download_bytes=chain_after.bytes_down-chain_before.bytes_down;
    }
    uint64_t checksum = UINT64_C(14695981039346656037);
    const unsigned char *logit_bytes = (const unsigned char *)state.logits;
    for (size_t i = 0; i < (size_t)m->vocab * sizeof(float); i++) {
        checksum ^= logit_bytes[i];
        checksum *= UINT64_C(1099511628211);
    }
    uint64_t logical_bytes = forward_matrix_bytes(m) * (uint64_t)tokens;
    if (final_only) logical_bytes -= m->output.t->nbytes * (uint64_t)(tokens - 1);
    printf("{\"loops\":%d,\"cache\":\"%s\",\"context\":%d,\"tokens\":%d,"
           "\"warmup_tokens\":1,\"load_seconds\":%.9g,\"cold_forward_seconds\":%.9g,"
           "\"forward_seconds\":%.9g,\"tokens_per_second\":%.9g,"
           "\"mean_inter_token_ms\":%.9g,\"min_inter_token_ms\":%.9g,\"max_inter_token_ms\":%.9g,"
           "\"matvec_seconds\":%.9g,\"non_matvec_seconds\":%.9g,\"matvec_calls\":%llu,"
           "\"activation_h2d_bytes\":%llu,\"activation_d2h_bytes\":%llu,"
           "\"logical_matrix_bytes_per_token\":%llu,\"gpu_tensor_count\":%zu,"
           "\"gpu_tensor_bytes\":%zu,\"host_kv_bytes\":%zu,\"output_projection_calls\":%d,"
           "\"logical_matrix_bytes_total\":%llu,\"final_logits_fnv1a64\":\"%016llx\","
            "\"final_logit0\":%.9g,\"execution\":\"%s\",\"device_kv_bytes\":%zu,"
            "\"matrix_api_timing_available\":%s,\"chain_waits\":%llu,\"chain_ops\":%llu,"
             "\"latency_samples\":\"%s\",\"device_timing_enabled\":%s,\"device_stream_intervals_ms\":[",
           m->loops, argv[3], context, tokens, load_seconds, cold_forward_seconds,
           total_s, tokens / total_s, total_s * 1000 / tokens, min_s * 1000, max_s * 1000,
           profile.seconds, total_s - profile.seconds, (unsigned long long)profile.calls,
           (unsigned long long)profile.upload_bytes, (unsigned long long)profile.download_bytes,
           (unsigned long long)forward_matrix_bytes(m), tensor_count, tensor_bytes,
            m->cuda_resident?0:dory_state_kv_bytes(&state), final_only ? 1 : tokens,
            (unsigned long long)logical_bytes, (unsigned long long)checksum, state.logits[0],
            m->cuda_resident?"resident":"matrix-offload",m->cuda_resident?dory_state_kv_bytes(&state):0,
            m->cuda_resident?"false":"true",
            chain_after.waits-chain_before.waits,chain_after.ops-chain_before.ops,
             prefill?"one-prefill-span-not-ITL":final_only && m->cuda_resident?"enqueue-except-final-sync":"synchronous-logits",
             state.device && state.device->timing?"true":"false");
    for(int i=0;i<CC_DORY_TIMING_BUCKETS;i++)
        printf("%s%.9g",i?",":"",state.device?state.device->timed.ms[i]-timing_before.ms[i]:0.);
    printf("],\"device_stream_interval_counts\":[");
    for(int i=0;i<CC_DORY_TIMING_BUCKETS;i++)
        printf("%s%llu",i?",":"",state.device?state.device->timed.intervals[i]-timing_before.intervals[i]:0);
    printf("],\"device_timing_bucket_order\":[\"embedding\",\"matrix\",\"normalization\",\"pointwise\",\"rope\",\"attention\",\"residual\",\"copy\"],"
           "\"prefill_requested\":%s,\"prefill_span_seconds\":%.9g,\"prefill_batch_capacity\":%d}\n",
           prefill?"true":"false",prefill?total_s:0.,state.device?state.device->batch_rows:1);
    rc = 0;
done:
#ifdef _WIN32
    if(activity_active && activity_stop)activity_stop();
#endif
    if (rc) fprintf(stderr, "dory_profile: %s\n", m->err);
    free(prompt);
    dory_state_free(&state);
    dory_model_free(m);
    free(m);
    return rc;
}
