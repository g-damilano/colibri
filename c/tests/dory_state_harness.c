#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "../dory.h"

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && strcmp(argv[2], "--cuda"))) return 2;
    for (int cache = 0; cache < 2; cache++) for (int loops = 1; loops <= 4; loops++) {
        DoryModel *m = calloc(1, sizeof *m);
        DoryState a = {0}, b = {0}, fresh = {0};
        assert(m);
        const char *mode = cache ? "last_loop" : "per_loop";
        if (dory_model_load(m, argv[1], loops, mode) || (argc == 3 && dory_cuda_enable(m, 0))) {
            fprintf(stderr, "%s\n", m->err); dory_model_free(m); free(m); return 1;
        }
        assert(dory_state_init(&a, m, 6, 1) == 0);
        assert(dory_state_init(&b, m, 6, 3) == 0);
        assert(dory_state_init(&fresh, m, 6, 1) == 0);
        int expected_slots = 0;
        for (int p = 0; p < m->layers; p++) if (m->pattern[p] != '-')
            expected_slots += p >= m->ni && p < m->ni + m->nr && !cache ? loops : 1;
        size_t expected_bytes = (size_t)expected_slots * 6 * m->nk * m->hd * sizeof(float) * 2;
        assert(dory_state_kv_bytes(&a) == expected_bytes);
        size_t logits_bytes = (size_t)m->vocab * sizeof(float);
        float *saved = malloc(logits_bytes * 4);
        assert(saved);
        for (int t = 0; t < 4; t++) {
            assert(dory_forward(&a, t + 1) == 0);
            assert(dory_forward(&b, t + 1) == 0);
            assert(memcmp(a.logits, b.logits, logits_bytes) == 0);
            memcpy(saved + (size_t)t * m->vocab, a.logits, logits_bytes);
        }
        uint64_t full_calls = m->cuda_matvecs;
        dory_state_reset(&b);
        for (int t = 0; t < 4; t++) {
            assert(dory_forward_logits(&b, t + 1, t == 3) == 0);
            /* Omitted output heads must not touch the caller's logits. */
            assert(memcmp(b.logits, saved + (size_t)3 * m->vocab, logits_bytes) == 0);
        }
        assert(a.position == b.position);
        assert(memcmp(a.h, b.h, (size_t)m->d * sizeof(float)) == 0);
        if (m->cuda_enabled) assert(m->cuda_matvecs - full_calls == full_calls / 2 - 3);
        for (int slot = 0; slot < m->virtual_layers; slot++) if (a.keys[slot]) {
            size_t bytes = (size_t)6 * m->nk * m->hd * sizeof(float);
            assert(memcmp(a.keys[slot], b.keys[slot], bytes) == 0);
            assert(memcmp(a.values[slot], b.values[slot], bytes) == 0);
        }
        dory_state_reset(&a);
        assert(a.position == 0 && b.position == 4);
        for (int t = 0; t < 3; t++) {
            assert(dory_forward(&a, t + 1) == 0);
            assert(memcmp(a.logits, saved + (size_t)t * m->vocab, logits_bytes) == 0);
        }
        dory_state_reset(&a);
        assert(dory_forward(&a, 5) == 0 && dory_forward(&fresh, 5) == 0);
        assert(memcmp(a.logits, fresh.logits, logits_bytes) == 0);
        for (int t = 0; t < 5; t++) assert(dory_forward(&a, 1) == 0);
        assert(a.position == 6);
        assert(dory_forward(&a, 1) != 0 && a.position == 6);
        dory_state_reset(&a);
        assert(dory_forward(&a, m->vocab) != 0 && a.position == 0);
        dory_state_reset(&fresh);
        int prompt_ids[4]={1,2,3,4};
        assert(dory_prefill(&fresh,prompt_ids,4)==0 && fresh.position==4);
        assert(memcmp(fresh.logits,saved+(size_t)3*m->vocab,logits_bytes)==0);
        int invalid_ids[2]={1,m->vocab};
        assert(dory_prefill(&fresh,invalid_ids,2)!=0 && fresh.position==4);
        printf("depth=%d cache=%s kv_bytes=%zu isolation/reset/thread-exact/capacity/deferred-output=PASS\n",
               loops, mode, expected_bytes);
        free(saved);
        dory_state_free(&a); dory_state_free(&b); dory_state_free(&fresh);
        dory_model_free(m); free(m);
    }
    return 0;
}
