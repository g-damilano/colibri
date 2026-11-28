/* Native Dory GGUF runtime. Physical weights and virtual cache slots are distinct. */
#ifndef COLI_DORY_H
#define COLI_DORY_H

#include <math.h>
#include <stdarg.h>
#include <limits.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "gguf.h"
#ifdef COLI_CUDA
#include "backend_cuda.h"
#include "cuda_chain.h"
#endif

#define DORY_MAX_LAYERS 512

typedef struct {
    const gguf_tensor *t;
    uint8_t *raw;
#ifdef COLI_CUDA
    ColiCudaTensor *gpu;
#endif
} DoryWeight;

typedef struct {
    DoryWeight q, k, v, gate, out, up, down;
    float *alpha, *qk_scale, *gate_scale, *up_scale;
} DoryLayer;

typedef struct {
    gguf_ctx gg;
    int d, f, vocab, nh, nk, hd, ni, nr, no, loops, layers, virtual_layers;
    int window, max_context, last_loop;
    float theta[2], init_std, alpha_init, gate_init;
    char pattern[DORY_MAX_LAYERS + 1], err[512];
    int profile[DORY_MAX_LAYERS];
    DoryWeight embedding, output;
    float *output_scale;
    int cuda_enabled, cuda_device, cuda_resident;
    uint64_t cuda_matvecs;
#ifdef COLI_CUDA
    void *cuda_weight_arena;
    size_t cuda_weight_arena_bytes, cuda_weight_tensor_bytes;
    int cuda_weight_arena_requested, cuda_weight_arena_ready, cuda_weight_arena_tensors, cuda_weight_arena_device;
#endif
    DoryLayer layer[DORY_MAX_LAYERS];
} DoryModel;

typedef struct {
    DoryModel *model;
    int capacity, position, threads, row_width, logits_position;
    struct DoryPrefix *prefix;
    float **keys, **values;
    float *h, *input, *residual, *branch, *q, *k, *v, *gate, *up, *attn;
    float *scores, *rows, *logits;
    void (*trace)(const float *, int, int, void *);
    void *trace_arg;
#ifdef COLI_CUDA
    struct DoryDeviceState *device;
#endif
} DoryState;

static int dory_fail(DoryModel *m, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    vsnprintf(m->err, sizeof m->err, fmt, ap); va_end(ap);
    return -1;
}

static int dory_integer(DoryModel *m, const char *name, int max) {
    char key[128]; snprintf(key, sizeof key, "dory.%s", name);
    const gguf_kv *kv = gguf_get(&m->gg, key);
    int64_t v = gguf_get_int(&m->gg, key, -1);
    if (!kv || kv->type == GGUF_T_BOOL || v < 1 || v > max)
        return dory_fail(m, "invalid metadata %s", key);
    return (int)v;
}

static float dory_positive(DoryModel *m, const char *name) {
    char key[128]; snprintf(key, sizeof key, "dory.%s", name);
    const gguf_kv *kv = gguf_get(&m->gg, key);
    float v = (float)gguf_get_float(&m->gg, key, NAN);
    if (!kv || kv->type == GGUF_T_BOOL || !(v > 0) || !isfinite(v)) {
        dory_fail(m, "invalid metadata %s", key);
        return NAN;
    }
    return v;
}

static const gguf_tensor *dory_tensor(DoryModel *m, const char *name, int n, int a, int b) {
    const gguf_tensor *t = gguf_mark(&m->gg, name);
    if (!t || t->n_dims != n || t->ne[0] != a || (n == 2 && t->ne[1] != b)) {
        if (n == 1) dory_fail(m, "%s: expected GGUF shape [%d]", name, a);
        else dory_fail(m, "%s: expected GGUF shape [%d,%d]", name, a, b);
        return NULL;
    }
    if (t->type != GQ_F32 && t->type != GQ_F16 && t->type != GQ_BF16 &&
            (n == 1 || (t->type != GQ_Q5_K && t->type != GQ_Q6_K))) {
        dory_fail(m, "%s: unsupported type %d", name, t->type);
        return NULL;
    }
    return t;
}

static int dory_weight(DoryModel *m, DoryWeight *w, const char *name, int a, int b) {
    w->t = dory_tensor(m, name, 2, a, b);
    return w->t ? 0 : -1;
}

static float *dory_vector(DoryModel *m, const char *name, int n) {
    const gguf_tensor *t = dory_tensor(m, name, 1, n, 0);
    if (!t) return NULL;
    float *v = (float *)malloc((size_t)n * sizeof(float));
    if (!v) { dory_fail(m, "out of memory: %s", name); return NULL; }
    if (gguf_read_f32(&m->gg, t, v)) {
        free(v); dory_fail(m, "cannot read %s", name); return NULL;
    }
    for (int i = 0; i < n; i++) if (!isfinite(v[i])) {
        free(v); dory_fail(m, "non-finite scale: %s", name); return NULL;
    }
    return v;
}

static int dory_weight_read(DoryModel *m, DoryWeight *w) {
    if (!w->t) return 0;
    if ((uint64_t)w->t->nbytes > SIZE_MAX)
        return dory_fail(m, "weight too large: %s", w->t->name);
    w->raw = (uint8_t *)malloc((size_t)w->t->nbytes);
    if (!w->raw) return dory_fail(m, "out of memory: %s", w->t->name);
    if (gguf_read(&m->gg, w->t, w->raw, 0, w->t->nbytes))
        return dory_fail(m, "cannot read %s", w->t->name);
    return 0;
}

static void dory_model_free(DoryModel *m) {
#ifdef COLI_CUDA
    if (m->embedding.gpu) coli_cuda_tensor_free(m->embedding.gpu);
    if (m->output.gpu) coli_cuda_tensor_free(m->output.gpu);
    for (int i = 0; i < DORY_MAX_LAYERS; i++) {
        DoryLayer *l = &m->layer[i];
        DoryWeight *weights[] = {&l->q, &l->k, &l->v, &l->gate, &l->out, &l->up, &l->down};
        for (int j = 0; j < 7; j++) if (weights[j]->gpu) coli_cuda_tensor_free(weights[j]->gpu);
    }
    if (m->cuda_weight_arena) coli_cuda_pipe_free(m->cuda_weight_arena_device,m->cuda_weight_arena);
    if (m->cuda_resident) cc_shutdown();
    if (m->cuda_enabled) coli_cuda_shutdown();
#endif
    free(m->embedding.raw); free(m->output.raw); free(m->output_scale);
    for (int i = 0; i < DORY_MAX_LAYERS; i++) {
        DoryLayer *l = &m->layer[i];
        free(l->q.raw); free(l->k.raw); free(l->v.raw); free(l->gate.raw);
        free(l->out.raw); free(l->up.raw); free(l->down.raw);
        free(l->alpha); free(l->qk_scale); free(l->gate_scale); free(l->up_scale);
    }
    gguf_close(&m->gg);
}

static int dory_model_load(DoryModel *m, const char *path, int loops, const char *cache) {
    memset(m, 0, sizeof *m);
    if (gguf_open(&m->gg, path)) return dory_fail(m, "%s", m->gg.err);
    const char *arch = gguf_get_str(&m->gg, "general.architecture");
    if (!arch || strcmp(arch, "dory")) return dory_fail(m, "not a Dory GGUF");
    m->layers = dory_integer(m, "block_count", DORY_MAX_LAYERS);
    m->ni = dory_integer(m, "input_layer_count", DORY_MAX_LAYERS);
    m->nr = dory_integer(m, "recurrent_layer_count", DORY_MAX_LAYERS);
    m->no = dory_integer(m, "output_layer_count", DORY_MAX_LAYERS);
    int stored_loops = dory_integer(m, "num_loops", 4);
    if (m->layers < 0 || m->ni < 0 || m->nr < 0 || m->no < 0 || stored_loops < 0) return -1;
    m->loops = loops ? loops : stored_loops;
    if (m->loops < 1 || m->loops > 4) return dory_fail(m, "loops must be 1..4");
    m->virtual_layers = m->ni + m->nr * m->loops + m->no;
    if (m->ni + m->nr + m->no != m->layers ||
            m->virtual_layers > DORY_MAX_LAYERS) return dory_fail(m, "invalid recurrence geometry");
    const char *pattern = gguf_get_str(&m->gg, "dory.layer_pattern");
    const gguf_kv *profile = gguf_get(&m->gg, "dory.rope.profile");
    if (!pattern || strlen(pattern) != (size_t)m->layers ||
            strspn(pattern, "S*-") != (size_t)m->layers || !strchr(pattern, 'S') || !strchr(pattern, '*') ||
            !profile || profile->type != GGUF_T_ARRAY || profile->n != (uint64_t)m->layers ||
            (profile->atype != GGUF_T_U32 && profile->atype != GGUF_T_I32))
        return dory_fail(m, "invalid attention/RoPE pattern");
    strcpy(m->pattern, pattern);
    for (int i = 0; i < m->layers; i++) {
        uint32_t p; memcpy(&p, (const uint8_t *)profile->arr + 4 * i, 4);
        if (p < 1 || p > 2) return dory_fail(m, "invalid RoPE profile at %d", i);
        m->profile[i] = (int)p;
    }
    const char *stored_cache = gguf_get_str(&m->gg, "dory.recurrent_kv_cache_mode");
    if (!stored_cache && gguf_get(&m->gg, "dory.recurrent_kv_cache_mode"))
        return dory_fail(m, "invalid stored recurrent KV cache mode type");
    if (!stored_cache) stored_cache = "per_loop";
    if (strcmp(stored_cache, "per_loop") && strcmp(stored_cache, "last_loop"))
        return dory_fail(m, "invalid stored recurrent KV cache mode");
    if (!cache) cache = stored_cache;
    if (strcmp(cache, "per_loop") && strcmp(cache, "last_loop"))
        return dory_fail(m, "invalid recurrent KV cache mode");
    m->last_loop = !strcmp(cache, "last_loop");
    m->d = dory_integer(m, "embedding_length", 65536);
    m->f = dory_integer(m, "feed_forward_length", 1048576);
    m->nh = dory_integer(m, "attention.head_count", 1024);
    m->nk = dory_integer(m, "attention.head_count_kv", 1024);
    m->hd = dory_integer(m, "attention.key_length", 4096);
    m->window = dory_integer(m, "attention.sliding_window", 1048576);
    m->max_context = dory_integer(m, "context_length", 1048576);
    if (m->d < 0 || m->f < 0 || m->nh < 0 || m->nk < 0 || m->hd < 0 || m->window < 0 || m->max_context < 0)
        return -1;
    if (m->nh % m->nk || m->hd % 2 ||
            dory_integer(m, "attention.value_length", 4096) != m->hd ||
            dory_integer(m, "rope.dimension_count", 4096) != m->hd)
        return dory_fail(m, "invalid attention dimensions");
    m->theta[0] = dory_positive(m, "rope.freq_base");
    m->theta[1] = dory_positive(m, "rope.freq_base_2");
    m->init_std = dory_positive(m, "init_std");
    m->alpha_init = dory_positive(m, "alpha_init");
    m->gate_init = dory_positive(m, "gate_init");
    if (!isfinite(m->theta[0]) || !isfinite(m->theta[1]) || !isfinite(m->init_std) ||
            !isfinite(m->alpha_init) || !isfinite(m->gate_init)) return -1;
    const gguf_tensor *emb = gguf_find(&m->gg, "token_embd.weight");
    if (!emb || emb->n_dims != 2 || emb->ne[1] < 1 || emb->ne[1] > 1048576)
        return dory_fail(m, "invalid embedding vocabulary");
    m->vocab = (int)emb->ne[1];
    if (dory_weight(m, &m->embedding, "token_embd.weight", m->d, m->vocab) ||
            dory_weight(m, &m->output, "output.weight", m->d, m->vocab)) return -1;
    m->output_scale = dory_vector(m, "output_scale.weight", m->vocab);
    if (!m->output_scale) return -1;
    const int q = m->nh * m->hd, k = m->nk * m->hd;
    char name[128];
    for (int i = 0; i < m->layers; i++) {
        DoryLayer *l = &m->layer[i];
        #define DY_NAME(s) (snprintf(name, sizeof name, "blk.%d." s ".weight", i), name)
        #define DY_W(field, a, b, role) if (dory_weight(m, &l->field, DY_NAME(role), a, b)) return -1
        #define DY_V(field, n, role) if (!(l->field = dory_vector(m, DY_NAME(role), n))) return -1
        DY_V(alpha, m->d, "residual_alpha");
        if (m->pattern[i] == '-') {
            DY_W(gate, m->d, m->f, "ffn_gate"); DY_W(up, m->d, m->f, "ffn_up");
            DY_W(down, m->f, m->d, "ffn_down");
            DY_V(gate_scale, m->f, "ffn_gate_scale"); DY_V(up_scale, m->f, "ffn_up_scale");
        } else {
            DY_W(q, m->d, q, "attn_q"); DY_W(k, m->d, k, "attn_k");
            DY_W(v, m->d, k, "attn_v"); DY_W(gate, m->d, q, "attn_gate");
            DY_W(out, q, m->d, "attn_output");
            DY_V(qk_scale, q, "attn_qk_scale"); DY_V(gate_scale, q, "attn_gate_scale");
        }
        #undef DY_V
        #undef DY_W
        #undef DY_NAME
    }
    for (int i = 0; i < m->gg.n_tensors; i++) if (!m->gg.t[i].used)
        return dory_fail(m, "unconsumed tensor %s", m->gg.t[i].name);
    if (dory_weight_read(m, &m->embedding) || dory_weight_read(m, &m->output)) return -1;
    for (int i = 0; i < m->layers; i++) {
        DoryLayer *l = &m->layer[i];
        DoryWeight *w[] = {&l->q, &l->k, &l->v, &l->gate, &l->out, &l->up, &l->down};
        for (int j = 0; j < 7; j++) if (dory_weight_read(m, w[j])) return -1;
    }
    return 0;
}

static int dory_cuda_enable(DoryModel *m, int device) {
#ifdef COLI_CUDA
    if (!gq_exact_mode()) return dory_fail(m, "Dory CUDA requires GQ_EXACT=1 for FP32 block decoding");
    const char *arena=getenv("DORY_CUDA_WEIGHT_ARENA");
    const char *requested_resident=getenv("DORY_CUDA_RESIDENT");
    if(arena && strcmp(arena,"0") && strcmp(arena,"1"))
        return dory_fail(m,"DORY_CUDA_WEIGHT_ARENA must be 0 or 1");
    if(arena && !strcmp(arena,"1") && (!requested_resident || strcmp(requested_resident,"1")))
        return dory_fail(m,"weight arena requires DORY_CUDA_RESIDENT=1; no fallback");
    if (!coli_cuda_init(&device, 1)) return dory_fail(m, "CUDA initialization failed; no CPU fallback");
    m->cuda_enabled = 1; m->cuda_device = device;
    const char *resident = getenv("DORY_CUDA_RESIDENT");
    if (resident && strcmp(resident, "0")) {
        if (strcmp(resident, "1")) return dory_fail(m, "DORY_CUDA_RESIDENT must be 0 or 1");
        if (!cc_dory_resident_ready() || !cc_init(device))
            return dory_fail(m, "Dory resident CUDA capability unavailable; no fallback");
        m->cuda_resident = 1;
    }
    m->cuda_weight_arena_requested=arena && !strcmp(arena,"1");
    return 0;
#else
    (void)device;
    return dory_fail(m, "this Dory binary has no CUDA backend");
#endif
}

static int dory_physical(const DoryModel *m, int virtual_layer) {
    int end = m->ni + m->nr * m->loops;
    return virtual_layer < m->ni ? virtual_layer :
           virtual_layer < end ? m->ni + (virtual_layer - m->ni) % m->nr :
           m->ni + m->nr + virtual_layer - end;
}

static int dory_cache_slot(const DoryModel *m, int virtual_layer) {
    int p = dory_physical(m, virtual_layer);
    return m->last_loop && p >= m->ni && p < m->ni + m->nr ? p : virtual_layer;
}

static void dory_norm(float *x, int n) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)(x[i] * x[i]);
    float r = 1.f / sqrtf((float)(ss / n) + 1e-6f / n), scale = 1.f / sqrtf((float)n);
    for (int i = 0; i < n; i++) { x[i] *= r; x[i] *= scale; }
}

#ifdef COLI_CUDA
#include "dory_cuda_resident.h"
#endif
static void dory_prefix_free(DoryState *s);
static void dory_prefix_invalidate(DoryState *s);
static void dory_prefix_before_write(DoryState *s);

static void dory_state_free(DoryState *s) {
    dory_prefix_free(s);
#ifdef COLI_CUDA
    dory_device_free(s);
#endif
    if (s->model) for (int i = 0; i < s->model->virtual_layers; i++) {
        if (s->keys) free(s->keys[i]);
        if (s->values) free(s->values[i]);
    }
    free(s->keys); free(s->values);
    free(s->h); free(s->input); free(s->residual); free(s->branch);
    free(s->q); free(s->k); free(s->v); free(s->gate); free(s->up); free(s->attn);
    free(s->scores); free(s->rows); free(s->logits);
    memset(s, 0, sizeof *s);
}

static int dory_state_init(DoryState *s, DoryModel *m, int capacity, int threads) {
    memset(s, 0, sizeof *s); s->model = m;
    if (capacity < 1 || capacity > m->max_context || threads < 1 || threads > 256)
        return dory_fail(m, "invalid state capacity/thread count");
    s->capacity = capacity; s->threads = threads;
#ifdef COLI_CUDA
    if (m->cuda_resident) return dory_device_init(s);
#endif
    const int q = m->nh * m->hd, k = m->nk * m->hd;
    int wide = m->d > q ? m->d : q;
    if (wide < m->f) wide = m->f;
    s->row_width = wide;
    #define DY_ALLOC(field, count) do { \
        size_t sz = (size_t)(count); \
        if (sz > SIZE_MAX / sizeof(float) || !(s->field = (float *)calloc(sz, sizeof(float)))) \
            return dory_fail(m, "out of memory: " #field); \
    } while (0)
    DY_ALLOC(h, m->d); DY_ALLOC(input, m->d); DY_ALLOC(residual, m->d); DY_ALLOC(branch, m->d);
    DY_ALLOC(q, q); DY_ALLOC(k, k); DY_ALLOC(v, k); DY_ALLOC(gate, wide); DY_ALLOC(up, wide);
    DY_ALLOC(attn, q); DY_ALLOC(scores, (size_t)capacity * m->nh);
    DY_ALLOC(rows, (size_t)wide * threads); DY_ALLOC(logits, m->vocab);
    #undef DY_ALLOC
    s->keys = (float **)calloc((size_t)m->virtual_layers, sizeof(float *));
    s->values = (float **)calloc((size_t)m->virtual_layers, sizeof(float *));
    if (!s->keys || !s->values) return dory_fail(m, "out of memory: cache index");
    for (int i = 0; i < m->virtual_layers; i++) {
        if (m->pattern[dory_physical(m, i)] == '-') continue;
        int slot = dory_cache_slot(m, i);
        if (s->keys[slot]) continue;
        size_t n = (size_t)capacity * k;
        if (n > SIZE_MAX / sizeof(float)) return dory_fail(m, "KV allocation overflow");
        s->keys[slot] = (float *)calloc(n, sizeof(float));
        s->values[slot] = (float *)calloc(n, sizeof(float));
        if (!s->keys[slot] || !s->values[slot]) return dory_fail(m, "out of memory: KV cache");
    }
    return 0;
}

static void dory_state_reset(DoryState *s) {
    /* Entries after position are invisible; every new position is overwritten. */
    s->position = 0;
    s->logits_position = 0;
    dory_prefix_invalidate(s);
}

static size_t dory_state_kv_bytes(const DoryState *s) {
#ifdef COLI_CUDA
    if (s->device) return dory_device_kv_bytes(s);
#endif
    size_t row = (size_t)s->capacity * s->model->nk * s->model->hd * sizeof(float);
    size_t bytes = 0;
    for (int i = 0; i < s->model->virtual_layers; i++) {
        if (s->keys[i]) bytes += row;
        if (s->values[i]) bytes += row;
    }
    return bytes;
}

static int dory_matvec(DoryState *s, DoryWeight *w, float *out, const float *x) {
    int in = (int)w->t->ne[0], nout = (int)w->t->ne[1];
    int64_t rb = gq_row_bytes(w->t->type, in);
    for (int i = 0; i < in; i++) if (!isfinite(x[i]))
        return dory_fail(s->model, "non-finite matrix input");
#ifdef COLI_CUDA
    if (s->model->cuda_enabled) {
        int fmt = w->t->type == GQ_F32 ? 0 : 100 + w->t->type;
        if (!coli_cuda_matmul(&w->gpu, out, x, w->raw, NULL, fmt, 1, in, nout,
                              s->model->cuda_device, 0))
            return dory_fail(s->model, "CUDA matvec failed: %s; no CPU fallback", w->t->name);
        s->model->cuda_matvecs++;
        return 0;
    }
#endif
    int bad = 0;
    #pragma omp parallel for num_threads(s->threads) reduction(|:bad) schedule(static)
    for (int o = 0; o < nout; o++) {
        int thread = 0;
        #ifdef _OPENMP
        thread = omp_get_thread_num();
        #endif
        float *row = s->rows + (size_t)thread * s->row_width;
        if (gq_dequant_row(w->t->type, w->raw + (int64_t)o * rb, row, in)) bad = 1;
        else out[o] = gq_dot_f32(row, x, in);
    }
    return bad ? dory_fail(s->model, "matvec failed: %s", w->t->name) : 0;
}

static void dory_rope(float *x, int heads, int hd, int pos, float theta) {
    float step = powf(theta, -2.f / hd), angle = (float)pos;
    for (int j = 0; j < hd / 2; j++) {
        float c = cosf(angle), si = sinf(angle);
        for (int h = 0; h < heads; h++) {
            float *p = x + h * hd;
            float a = p[j], b = p[j + hd / 2];
            p[j] = a * c - b * si;
            p[j + hd / 2] = a * si + b * c;
        }
        angle *= step;
    }
}

static int dory_forward_logits(DoryState *s, int token, int need_logits) {
    DoryModel *m = s->model;
    if (token < 0 || token >= m->vocab || s->position >= s->capacity)
        return dory_fail(m, "invalid token or context capacity exhausted");
    dory_prefix_before_write(s);
#ifdef COLI_CUDA
    if (s->device) {
        int rc=dory_device_forward(s, token, need_logits);
        if(!rc && need_logits)s->logits_position=s->position;
        if(rc)dory_prefix_invalidate(s);
        return rc;
    }
#endif
    const int d = m->d, q = m->nh * m->hd, k = m->nk * m->hd, pos = s->position;
    int64_t rb = gq_row_bytes(m->embedding.t->type, d);
    if (gq_dequant_row(m->embedding.t->type, m->embedding.raw + (int64_t)token * rb, s->h, d))
        return dory_fail(m, "embedding decode failed");
    const int recurrent_end = m->ni + m->nr * m->loops;
    for (int vlayer = 0; vlayer < m->virtual_layers; vlayer++) {
        int p = dory_physical(m, vlayer);
        DoryLayer *l = &m->layer[p];
        if (vlayer == m->ni) memcpy(s->input, s->h, (size_t)d * sizeof(float));
        if (vlayer >= m->ni && vlayer < recurrent_end && (vlayer - m->ni) % m->nr == 0) {
            for (int j = 0; j < d; j++) s->h[j] += s->input[j];
            dory_norm(s->h, d);
        }
        memcpy(s->residual, s->h, (size_t)d * sizeof(float));
        if (m->pattern[p] == '-') {
            if (dory_matvec(s, &l->gate, s->gate, s->h) ||
                    dory_matvec(s, &l->up, s->up, s->h)) return -1;
            for (int j = 0; j < m->f; j++) {
                float g = s->gate[j] * (sqrtf((float)d) * l->gate_scale[j]);
                float u = s->up[j] * (sqrtf((float)d) * l->up_scale[j]);
                s->gate[j] = (g / (1.f + expf(-g))) * u;
            }
            dory_norm(s->gate, m->f);
            if (dory_matvec(s, &l->down, s->branch, s->gate)) return -1;
        } else {
            if (dory_matvec(s, &l->q, s->q, s->h) || dory_matvec(s, &l->k, s->k, s->h) ||
                    dory_matvec(s, &l->v, s->v, s->h) || dory_matvec(s, &l->gate, s->gate, s->h)) return -1;
            float theta = m->theta[m->profile[p] - 1];
            dory_rope(s->q, m->nh, m->hd, pos, theta); dory_rope(s->k, m->nk, m->hd, pos, theta);
            for (int h = 0; h < m->nh; h++) dory_norm(s->q + h * m->hd, m->hd);
            for (int h = 0; h < m->nk; h++) dory_norm(s->k + h * m->hd, m->hd);
            for (int j = 0; j < q; j++) {
                float scale = l->qk_scale[j] * (sqrtf((float)m->hd) / m->init_std);
                s->q[j] *= scale * scale;
            }
            int slot = dory_cache_slot(m, vlayer);
            memcpy(s->keys[slot] + (size_t)pos * k, s->k, (size_t)k * sizeof(float));
            memcpy(s->values[slot] + (size_t)pos * k, s->v, (size_t)k * sizeof(float));
            int first = m->pattern[p] == 'S' && pos + 1 > m->window ? pos + 1 - m->window : 0;
            for (int h = 0; h < m->nh; h++) {
                int kh = h / (m->nh / m->nk);
                float *scores = s->scores + (size_t)h * s->capacity, max = -INFINITY;
                for (int t = first; t <= pos; t++) {
                    const float *key = s->keys[slot] + (size_t)t * k + kh * m->hd;
                    float value = gq_dot_f32(s->q + h * m->hd, key, m->hd) / sqrtf((float)m->hd);
                    scores[t] = value; if (value > max) max = value;
                }
                double sum = 0;
                for (int t = first; t <= pos; t++) { scores[t] = expf(scores[t] - max); sum += scores[t]; }
                for (int j = 0; j < m->hd; j++) {
                    float value = 0;
                    for (int t = first; t <= pos; t++)
                        value += (scores[t] / (float)sum) * s->values[slot][(size_t)t * k + kh * m->hd + j];
                    int idx = h * m->hd + j;
                    float scale = l->gate_scale[idx] * (sqrtf(m->gate_init) / m->init_std);
                    s->attn[idx] = value / (1.f + expf(-s->gate[idx] * (scale * scale)));
                }
            }
            dory_norm(s->attn, q);
            if (dory_matvec(s, &l->out, s->branch, s->attn)) return -1;
        }
        dory_norm(s->residual, d); dory_norm(s->branch, d);
        for (int j = 0; j < d; j++) {
            float alpha = fabsf(l->alpha[j] * (m->alpha_init / m->init_std));
            s->h[j] = s->residual[j] + (s->branch[j] - s->residual[j]) * alpha;
        }
        dory_norm(s->h, d);
        if (vlayer >= m->ni && vlayer < recurrent_end && (vlayer + 1 - m->ni) % m->nr == 0)
            dory_norm(s->h, d);
        if (s->trace) s->trace(s->h, d, vlayer, s->trace_arg);
    }
    if (need_logits) {
        if (dory_matvec(s, &m->output, s->logits, s->h)) return -1;
        for (int j = 0; j < m->vocab; j++) {
            s->logits[j] *= m->output_scale[j] * (1.f / m->init_std);
            if (!isfinite(s->logits[j])) return dory_fail(m, "non-finite logits at position %d", pos);
        }
    }
    s->position++;
    if(need_logits)s->logits_position=s->position;
    return 0;
}

/* Correctness/oracle interface: every position still returns its full logits. */
static int dory_forward(DoryState *s, int token) {
    return dory_forward_logits(s, token, 1);
}

/* Prompt continuation: final logits only. Validate the whole span before any
 * state mutation. Aliased last_loop caches and token-major debug traces stay
 * serial; per_loop can reorder independent virtual slots layer-major. */
static int dory_prefill_chunk_size(const DoryState *s,int remaining) {
#ifdef COLI_CUDA
    if(s->device && !s->model->last_loop && !s->trace)
        return remaining<s->device->batch_rows?remaining:s->device->batch_rows;
#endif
    return remaining>0?1:0;
}
static int dory_prefill_logits(DoryState *s,const int *tokens,int count,int need_logits) {
    if(!tokens || count<1 || count>s->capacity-s->position)
        return dory_fail(s->model,"invalid prefill span");
    for(int i=0;i<count;i++)if(tokens[i]<0 || tokens[i]>=s->model->vocab)
        return dory_fail(s->model,"invalid prefill token");
    dory_prefix_before_write(s);
    for(int i=0;i<count;) {
        int rows=dory_prefill_chunk_size(s,count-i);
#ifdef COLI_CUDA
        if(s->device) {
            if(dory_device_forward_rows(s,tokens+i,rows,need_logits && i+rows==count)) {
                dory_prefix_invalidate(s);return -1;
            }
            if(need_logits && i+rows==count)s->logits_position=s->position;
        } else
#endif
        if(dory_forward_logits(s,tokens[i],need_logits && i+1==count))return -1;
        i+=rows;
    }
    return 0;
}
static int dory_prefill(DoryState *s,const int *tokens,int count) {
    return dory_prefill_logits(s,tokens,count,1);
}
#include "dory_prefix.h"

#endif
