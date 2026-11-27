#include <assert.h>
#include <stdio.h>
#include "../dory.h"

int main(void) {
    float x[] = {3, 4, 0};
    dory_norm(x, 3);
    assert(fabsf(x[0] - .6f) < 1e-6f && fabsf(x[1] - .8f) < 1e-6f && x[2] == 0);
    float zero[8] = {0}; dory_norm(zero, 8);
    for (int i = 0; i < 8; i++) assert(zero[i] == 0);
    DoryModel *m = calloc(1, sizeof *m);
    assert(m);
    m->ni = 2; m->nr = 4; m->no = 2; m->layers = 8;
    for (int loops = 1; loops <= 4; loops++) {
        m->loops = loops; m->virtual_layers = 4 + loops * 4;
        for (int i = 0; i < m->virtual_layers; i++) {
            int p = i < 2 ? i : i < 2 + 4 * loops ? 2 + (i - 2) % 4 : i - 4 * (loops - 1);
            assert(dory_physical(m, i) == p);
            m->last_loop = 0; assert(dory_cache_slot(m, i) == i);
            m->last_loop = 1;
            assert(dory_cache_slot(m, i) == (p >= 2 && p < 6 ? p : i));
        }
    }
    DoryState state = {0};
    m->max_context = 4;
    assert(dory_state_init(&state, m, 0, 1) != 0);
    dory_state_free(&state);
    assert(dory_state_init(&state, m, 5, 1) != 0);
    dory_state_free(&state);
    free(m);
    puts("Dory L2, physical/virtual/cache indexing, invalid capacity: PASS");
    return 0;
}
