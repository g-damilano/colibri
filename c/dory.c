#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include "dory.h"

static int dory_arg_int(const char *text, int min, int max, int *out) {
    char *end; errno = 0;
    long v = strtol(text, &end, 10);
    if (errno || !*text || *end || v < min || v > max) return -1;
    *out = (int)v; return 0;
}

#ifndef DORY_NO_MAIN
#include "dory_serve.h"
static void dory_trace_write(const float *x, int n, int layer, void *arg) {
    (void)layer;
    if (fwrite(x, sizeof(float), (size_t)n, (FILE *)arg) != (size_t)n) {
        fprintf(stderr, "cannot write trace\n"); exit(1);
    }
}

int main(int argc, char **argv) {
    if ((argc == 1 || (argc == 2 && !strcmp(argv[1], "0"))) &&
        getenv("SERVE") && !strcmp(getenv("SERVE"), "1") && getenv("SNAP"))
        return dory_serve(getenv("SNAP"), getenv("CTX"));
    if (argc < 6) {
        fprintf(stderr, "usage: dory MODEL.gguf OUT.f32 LOOPS CACHE [--cuda] [--trace FILE] TOKEN_ID...\n");
        return 2;
    }
    int loops;
    if (dory_arg_int(argv[3], 1, 4, &loops)) { fprintf(stderr, "loops must be 1..4\n"); return 2; }
    DoryModel *m = (DoryModel *)calloc(1, sizeof *m);
    DoryState state = {0};
    if (!m) return 1;
    int rc = 1;
    FILE *out = NULL;
    FILE *trace = NULL;
    int first = 5;
    int cuda = 0;
    while (first < argc) {
        if (!strcmp(argv[first], "--cuda")) { cuda = 1; first++; }
        else if (!strcmp(argv[first], "--trace")) {
            if (trace || first + 2 >= argc) { if (trace) fclose(trace); free(m); return 2; }
            trace = fopen(argv[first + 1], "wb");
            if (!trace) { free(m); return 1; }
            first += 2;
        } else break;
    }
    if (first >= argc) { if (trace) fclose(trace); free(m); return 2; }
    if (dory_model_load(m, argv[1], loops, argv[4])) goto done;
    if (cuda && dory_cuda_enable(m, 0)) goto done;
    if (dory_state_init(&state, m, argc - first, 8)) goto done;
    if (trace) { state.trace = dory_trace_write; state.trace_arg = trace; }
    out = fopen(argv[2], "wb");
    if (!out) { dory_fail(m, "cannot open output: %s", strerror(errno)); goto done; }
    for (int i = first; i < argc; i++) {
        int token;
        if (dory_arg_int(argv[i], 0, m->vocab - 1, &token)) {
            dory_fail(m, "invalid token ID: %s", argv[i]); goto done;
        }
        if (dory_forward(&state, token)) goto done;
        if (fwrite(state.logits, sizeof(float), (size_t)m->vocab, out) != (size_t)m->vocab) {
            dory_fail(m, "cannot write logits"); goto done;
        }
        int best = 0;
        for (int j = 1; j < m->vocab; j++) if (state.logits[j] > state.logits[best]) best = j;
        printf("position=%d input=%d top=%d logit=%.9g vocab=%d\n",
               i - first, token, best, state.logits[best], m->vocab);
        fflush(stdout);
    }
    rc = 0;
    if (cuda) {
        size_t count = 0, bytes = 0;
#ifdef COLI_CUDA
        coli_cuda_stats(m->cuda_device, &count, &bytes);
#endif
        fprintf(stderr, "DORY_BACKEND cuda matvecs=%llu tensors=%zu bytes=%zu\n",
                (unsigned long long)m->cuda_matvecs, count, bytes);
    }
done:
    if (out && fclose(out)) rc = 1;
    if (trace && fclose(trace)) rc = 1;
    if (rc) fprintf(stderr, "dory: %s\n", m->err);
    dory_state_free(&state); dory_model_free(m); free(m);
    return rc;
}
#endif
