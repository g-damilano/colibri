/* CPU-only timings of the actual shared Dory/Qwen sampler, not a GPU proxy.
 * Build with -O3 -std=c11 -ffp-contract=off, without fast-math.
 * Run ONLY in an approved CPU measurement slot: executable --run [1..31].
 * No models, prompts, files or raw logit/token output. JSON goes to stdout.
 * Existing tests/test_qwen36_sample.c is the independent full-sort regression;
 * this probe has its own original-equation qsort reference/comparator, never
 * serve_sample_sorted or sample_prob_sort. --check runs correctness only,
 * without clocks or timing results. References/RNG checks stay outside timing.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

static unsigned rng_draws;
static int counted_rand(void) {
    rng_draws++;
    return rand();
}
#define rand counted_rand
#include "../qwen36_sample.h"
#undef rand

enum { VOCAB = 131072, MAX_REPS = 31 };
static double timer_scale;
static double now_seconds(void) {
#ifdef _WIN32
    LARGE_INTEGER value;
    if (!QueryPerformanceCounter(&value)) {
        fputs("performance clock unavailable\n", stderr);
        exit(1);
    }
    return (double)value.QuadPart * timer_scale;
#else
    struct timespec value;
    if (timespec_get(&value, TIME_UTC) != TIME_UTC) exit(1);
    return (double)value.tv_sec + (double)value.tv_nsec * 1e-9;
#endif
}

static uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= UINT32_C(0x7feb352d);
    x ^= x >> 15;
    x *= UINT32_C(0x846ca68b);
    return x ^ (x >> 16);
}

static void make_logits(float *lo, int shape) {
    for (int i = 0; i < VOCAB; i++) {
        uint32_t bits = mix32((uint32_t)i + UINT32_C(0xa341316c));
        /* Dyadic FP32 inputs: stable generation independent of libc rand(). */
        lo[i] = shape == 0 ? 0.f :
                shape == 1 ? -16.f + (float)(bits & 1023u) / 1024.f :
                -8.f + (float)(bits & 65535u) / 4096.f;
    }
    if (shape == 1) {
        for (int i = 0; i < 16; i++)
            lo[(i * 7919 + 13) % VOCAB] = 8.f - (float)i / 4.f;
    }
}

/* Independent full-sort equations, as in tests/test_qwen36_sample.c.
 * No candidate-header sorting helper/comparator/argmax or instrumented RNG. */
typedef struct { int count, greedy; double kept; } ProbeOracle;
static int oracle_desc(const void *a, const void *b) {
    const SampleProb *x = a, *y = b;
    if (x->p != y->p) return (y->p > x->p) - (x->p > y->p);
    return (x->id > y->id) - (x->id < y->id);
}
static ProbeOracle oracle_prepare(SampleProb *rank, const float *lo, int n,
                                  float temp, float top_p) {
    ProbeOracle ref = {0, 0, 0};
    for (int i = 1; i < n; i++) if (lo[i] > lo[ref.greedy]) ref.greedy = i;
    if (temp <= 0.f) return ref;
    double sum = 0;
    for (int i = 0; i < n; i++) {
        float p = expf((lo[i] - lo[ref.greedy]) / temp);
        sum += p;
        rank[i] = (SampleProb){p, i};
    }
    qsort(rank, (size_t)n, sizeof *rank, oracle_desc);
    double cut = top_p > 0.f && top_p < 1.f ? top_p * sum : sum;
    while (ref.count < n && ref.kept < cut) ref.kept += rank[ref.count++].p;
    return ref;
}
static int oracle_draw(const SampleProb *rank, ProbeOracle ref, float temp) {
    if (temp <= 0.f) return ref.greedy;
    double target = ((double)rand() / RAND_MAX) * ref.kept, acc = 0;
    int pick = rank[0].id;
    for (int i = 0; i < ref.count; i++) {
        acc += rank[i].p;
        if (acc >= target) { pick = rank[i].id; break; }
    }
    return pick;
}

static int compare_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static uint64_t checksum_token(uint64_t hash, int token) {
    for (int i = 0; i < 4; i++) {
        hash ^= ((uint32_t)token >> (8 * i)) & 255u;
        hash *= UINT64_C(0x100000001b3);
    }
    return hash;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--help")) {
        puts("CPU-only sampler probe: --run [cap 1..31; default 9], --check [draws 1..31; default 9]");
        return 0;
    }
    if (argc < 2 || argc > 3 ||
        (strcmp(argv[1], "--run") && strcmp(argv[1], "--check"))) {
        fputs("usage: dory_agent_path_sampling (--run|--check) [1..31]\n", stderr);
        return 2;
    }
    int correctness_only = !strcmp(argv[1], "--check");
    int reps = 9;
    if (argc == 3) {
        char *end;
        long value = strtol(argv[2], &end, 10);
        if (!*argv[2] || *end || value < 1 || value > MAX_REPS) return 2;
        reps = (int)value;
    }
    /* This header reads the variable only once, on the first sampler call.
     * Remove it rather than set "0", which the header treats as enabled. */
#ifdef _WIN32
    if (_putenv_s("COLI_LOGIT_DUMP", "")) return 1;
    LARGE_INTEGER frequency;
    if (!QueryPerformanceFrequency(&frequency)) return 1;
    timer_scale = 1.0 / (double)frequency.QuadPart;
#else
    (void)timer_scale;
    if (getenv("COLI_LOGIT_DUMP")) {
        fputs("unset COLI_LOGIT_DUMP before running\n", stderr);
        return 2;
    }
#endif
    float *lo = malloc((size_t)VOCAB * sizeof(float));
    SampleProb *oracle_rank = malloc((size_t)VOCAB * sizeof *oracle_rank);
    if (!lo || !oracle_rank) { free(lo); free(oracle_rank); return 1; }
    static const char *shapes[] = {"flat_tied", "peaked", "broad"};
    static const float temps[] = {0.f, 0.7f, 0.7f};
    static const float tops[] = {0.9f, 0.9f, 1.f};
    printf("{\"schema\":2,\"workload\":\"synthetic_cpu_sampler_only\","
           "\"mode\":\"%s\",\"reference\":\"independent_original_equation_qsort\","
           "\"compiler\":\"%s\",\"vocab\":%d,\"repetition_cap\":%d,"
           "\"adaptive_target_ms\":20,\"adaptive_min_samples_up_to_cap\":3,"
           "\"clock\":\"%s\",\"warmups_per_case\":%d,\"rand_max\":%d,"
           "\"rng_instrumentation\":\"one counter increment per sampler rand call\","
           "\"percentile_method\":\"nearest_rank\",\"cases\":[",
           correctness_only ? "correctness_only" : "timing", __VERSION__, VOCAB, reps,
#ifdef _WIN32
            correctness_only ? "none" : "QueryPerformanceCounter",
#else
            correctness_only ? "none" : "timespec_get_TIME_UTC",
#endif
           correctness_only ? 0 : 1, RAND_MAX);
    int first = 1;
    for (int shape = 0; shape < 3; shape++) {
        make_logits(lo, shape);
        for (int mode = 0; mode < 3; mode++) {
            int index = shape * 3 + mode;
            ProbeOracle ref = oracle_prepare(oracle_rank, lo, VOCAB, temps[mode], tops[mode]);
            int calls = reps;
            if (!correctness_only) {
                srand(1u);
                double warm_start = now_seconds();
                (void)serve_sample(lo, VOCAB, temps[mode], tops[mode]);
                double warm_seconds = now_seconds() - warm_start;
                if (warm_seconds > 0 && 0.020 / warm_seconds < (double)reps) {
                    int target = (int)ceil(0.020 / warm_seconds);
                    int minimum = reps < 3 ? reps : 3;
                    calls = target < minimum ? minimum : target;
                }
            }
            double timings[MAX_REPS], total = 0;
            unsigned total_draws = 0;
            uint64_t hash = UINT64_C(0xcbf29ce484222325);
            for (int rep = 0; rep < calls; rep++) {
                unsigned seed = UINT32_C(0x9e3779b9) * (unsigned)(index * 37 + rep + 1);
                srand(seed);
                int want = oracle_draw(oracle_rank, ref, temps[mode]);
                unsigned expected_draws = temps[mode] > 0.f ? 1u : 0u;
                int expected_next = rand();
                srand(seed);
                rng_draws = 0;
                double start = correctness_only ? 0 : now_seconds();
                int got = serve_sample(lo, VOCAB, temps[mode], tops[mode]);
                double elapsed = correctness_only ? 0 : now_seconds() - start;
                unsigned draws = rng_draws;
                int actual_next = rand();
                if (got < 0 || got >= VOCAB || got != want ||
                    draws != expected_draws || draws != (temps[mode] > 0.f ? 1u : 0u) ||
                    expected_next != actual_next || !(elapsed >= 0) || !isfinite(elapsed)) {
                    fprintf(stderr, "sampler/RNG validation failed in synthetic case %d\n", index);
                    free(lo);
                    free(oracle_rank);
                    return 1;
                }
                timings[rep] = elapsed * 1e3;
                total += timings[rep];
                total_draws += draws;
                hash = checksum_token(hash, got);
            }
            if (!correctness_only) qsort(timings, (size_t)calls, sizeof timings[0], compare_double);
            int p50 = (calls + 1) / 2 - 1, p95 = (95 * calls + 99) / 100 - 1;
            printf("%s{\"shape\":\"%s\",\"temperature\":%.2f,\"top_p\":%.2f,"
                   "\"samples\":%d,\"rng_draws\":%u,\"oracle_and_rng_passed\":true,"
                   "\"token_checksum_fnv1a64\":\"%016llx\"",
                   first ? "" : ",", shapes[shape], (double)temps[mode], (double)tops[mode],
                   calls, total_draws, (unsigned long long)hash);
            if (!correctness_only)
                printf(",\"min_ms\":%.9f,\"p50_ms\":%.9f,\"p95_ms\":%.9f,"
                       "\"max_ms\":%.9f,\"mean_ms\":%.9f",
                       timings[0], timings[p50], timings[p95], timings[calls - 1], total / calls);
            putchar('}');
            first = 0;
        }
    }
    puts("],\"passed\":true,\"limits\":\"synthetic; no model, D2H, API, or agent latency\"}");
    free(lo);
    free(oracle_rank);
    return 0;
}
