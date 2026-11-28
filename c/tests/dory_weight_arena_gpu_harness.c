/* Actual-device byte preservation and cross-state lifetime. No weight dumps. */
#include <assert.h>
#include <stdio.h>
#include "../dory.h"
int main(int argc,char **argv) {
    if(argc!=3)return 2;
    DoryModel *m=calloc(1,sizeof *m);DoryState s={0};assert(m);
    assert(!dory_model_load(m,argv[1],4,"per_loop") && !dory_cuda_enable(m,0));
    assert(!dory_state_init(&s,m,atoi(argv[2]),8) && m->cuda_weight_arena_ready);
    DoryWeight *slots[DORY_WEIGHT_SLOTS];int n=dory_weight_slots(m,slots);
    size_t cursor=0,checked=0,limit=16u<<20;
    uint8_t *scratch=malloc(limit);assert(scratch);
    for(int i=0;i<n;i++) {
        DoryWeight *w=slots[i];size_t offset=0,bytes=0;
        assert(!dory_arena_advance(m,w,&cursor,&offset,&bytes));
        size_t rb=(size_t)gq_row_bytes(w->t->type,w->t->ne[0]),pitch=(rb+3)&~(size_t)3;
        assert(pitch<=limit && coli_cuda_tensor_bytes(w->gpu)==bytes);
        size_t chunk_rows=limit/pitch,rows=(size_t)w->t->ne[1];
        for(size_t row=0;row<rows;) {
            size_t count=rows-row<chunk_rows?rows-row:chunk_rows,chunk=count*pitch;
            assert(coli_cuda_pipe_download(m->cuda_device,
                       (uint8_t *)m->cuda_weight_arena+offset+row*pitch,scratch,chunk));
            if(pitch==rb)assert(!memcmp(scratch,w->raw+row*rb,chunk));
            else for(size_t r=0;r<count;r++) {
                assert(!memcmp(scratch+r*pitch,w->raw+(row+r)*rb,rb));
                for(size_t pad=rb;pad<pitch;pad++)assert(!scratch[r*pitch+pad]);
            }
            checked+=chunk;row+=count;
        }
    }
    void *base=m->cuda_weight_arena;size_t arena_bytes=m->cuda_weight_arena_bytes;
    dory_state_free(&s);
    assert(!dory_state_init(&s,m,atoi(argv[2]),8) && m->cuda_weight_arena==base);
    dory_state_free(&s);
    assert(coli_cuda_pipe_download(m->cuda_device,base,scratch,64));
    assert(!memcmp(scratch,m->embedding.raw,64));
    assert(checked==m->cuda_weight_tensor_bytes);
    printf("PASS GPU arena tensors=%d checked_bytes=%zu arena_bytes=%zu exact_upload/padding/state_reuse/lifetime\n",
           n,checked,arena_bytes);
    free(scratch);dory_model_free(m);free(m);return 0;
}
