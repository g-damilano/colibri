// Test-only NVIDIA reference runner. Not linked into any Colibri engine.
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char ** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: dory-reference-logits MODEL OUT.f32 LOOPS CACHE TOKEN_ID...\n");
        return 2;
    }
    const int loops = std::atoi(argv[3]);
    if (loops < 1 || loops > 4 ||
        (std::strcmp(argv[4], "per_loop") && std::strcmp(argv[4], "last_loop"))) return 2;
    llama_backend_init();
    llama_model_kv_override overrides[3] = {};
    overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    std::strcpy(overrides[0].key, "dory.num_loops");
    overrides[0].val_i64 = loops;
    overrides[1].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    std::strcpy(overrides[1].key, "dory.recurrent_kv_cache_mode");
    std::strcpy(overrides[1].val_str, argv[4]);
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.kv_overrides = overrides;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 1;
    cp.n_ubatch = 1;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = false;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) { llama_model_free(model); return 1; }
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE * out = std::fopen(argv[2], "wb");
    if (!out) { llama_free(ctx); llama_model_free(model); return 1; }
    int rc = 0;
    for (int i = 5; i < argc && !rc; ++i) {
        char * end = nullptr;
        long id = std::strtol(argv[i], &end, 10);
        if (!*argv[i] || *end || id < 0 || id >= vocab) { rc = 2; break; }
        llama_token token = (llama_token) id;
        auto batch = llama_batch_get_one(&token, 1);
        if (llama_decode(ctx, batch)) { rc = 1; break; }
        const float * logits = llama_get_logits_ith(ctx, -1);
        int best = 0;
        for (int j = 0; j < vocab; ++j) {
            if (!std::isfinite(logits[j])) { rc = 1; break; }
            if (logits[j] > logits[best]) best = j;
        }
        if (!rc && std::fwrite(logits, sizeof(float), vocab, out) != (size_t) vocab) rc = 1;
        std::printf("position=%d input=%ld top=%d logit=%.9g vocab=%d\n",
                    i - 5, id, best, logits[best], vocab);
    }
    if (std::fclose(out)) rc = 1;
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return rc;
}
