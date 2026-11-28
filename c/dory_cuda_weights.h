/* Metadata-derived packed GPU arena. Borrowed tensor descriptors never own
 * the arena: destroy all descriptors before freeing its model-owned storage.
 * CPU planning is also available without a CUDA backend. */
#ifndef COLI_DORY_CUDA_WEIGHTS_H
#define COLI_DORY_CUDA_WEIGHTS_H
#define DORY_WEIGHT_SLOTS (2+7*DORY_MAX_LAYERS)
typedef struct {
    size_t bytes, tensor_bytes;
    int tensors;
} DoryWeightArenaPlan;

static int dory_weight_slots(DoryModel *m,DoryWeight **slots) {
    if(m->layers<1 || m->layers>DORY_MAX_LAYERS)return dory_fail(m,"invalid weight arena layer count");
    int n=0;
    if(m->embedding.t)slots[n++]=&m->embedding;
    if(m->output.t)slots[n++]=&m->output;
    for(int p=0;p<m->layers;p++) {
        DoryLayer *l=&m->layer[p];
        DoryWeight *w[]={&l->q,&l->k,&l->v,&l->gate,&l->out,&l->up,&l->down};
        for(int j=0;j<7;j++)if(w[j]->t)slots[n++]=w[j];
    }
    return n;
}
static int dory_arena_advance(DoryModel *m,const DoryWeight *w,size_t *cursor,
                              size_t *offset,size_t *bytes) {
    const gguf_tensor *t=w->t;
    if(!t || t->n_dims!=2 || t->ne[0]<1 || t->ne[0]>INT_MAX ||
       t->ne[1]<1 || t->ne[1]>INT_MAX)
        return dory_fail(m,"unsupported weight arena tensor geometry");
    if(t->type==GQ_F32)
        return dory_fail(m,"weight arena requires stored block formats; native F32 unsupported by borrowed-tensor API");
    if(t->ne[0]<32 || t->ne[0]%32)
        return dory_fail(m,"unsupported weight arena row geometry");
    int64_t rb=gq_row_bytes(t->type,t->ne[0]);
    if(rb<1 || (uint64_t)rb>SIZE_MAX-3 || *cursor>SIZE_MAX-255)
        return dory_fail(m,"weight arena size overflow/unsupported row");
    size_t padded=((size_t)rb+3)&~(size_t)3,rows=(size_t)t->ne[1];
    if((size_t)rb>SIZE_MAX/rows || padded>SIZE_MAX/rows ||
       t->nbytes<0 || (uint64_t)t->nbytes!=(uint64_t)rb*rows)
        return dory_fail(m,"weight arena tensor size overflow/mismatch");
    *offset=(*cursor+255)&~(size_t)255;*bytes=padded*rows;
    if(*bytes>SIZE_MAX-*offset)return dory_fail(m,"weight arena size overflow");
    *cursor=*offset+*bytes;
    return 0;
}
static int dory_weight_arena_plan(DoryModel *m,DoryWeightArenaPlan *plan) {
    memset(plan,0,sizeof *plan);
    DoryWeight *slots[DORY_WEIGHT_SLOTS];int n=dory_weight_slots(m,slots);
    if(n<1)return n<0?-1:dory_fail(m,"weight arena has no tensors");
    for(int i=0;i<n;i++) {
        size_t offset=0,bytes=0;
        if(dory_arena_advance(m,slots[i],&plan->bytes,&offset,&bytes))return -1;
        plan->tensor_bytes+=bytes;
    }
    plan->tensors=n;return 0;
}
#ifdef COLI_CUDA
static int dory_device_prepare_weight_arena(DoryModel *m) {
    if(m->cuda_weight_arena && m->cuda_device!=m->cuda_weight_arena_device)
        return dory_fail(m,"weight arena device changed; reload model; no fallback");
    if(m->cuda_weight_arena)
        return m->cuda_weight_arena_ready?0:dory_fail(m,"failed weight arena; reload model; no fallback");
    if(!m->cuda_weight_arena_requested)return 0;
    DoryWeightArenaPlan plan;
    if(dory_weight_arena_plan(m,&plan))return -1;
    DoryWeight *slots[DORY_WEIGHT_SLOTS];int n=dory_weight_slots(m,slots);
    if(n!=plan.tensors)return dory_fail(m,"weight arena metadata changed during initialization");
    for(int i=0;i<n;i++) {
        DoryWeight *w=slots[i];int block=coli_cuda_block_elems(100+w->t->type);
        if(w->gpu)return dory_fail(m,"weight arena requires fresh GPU tensor slots");
        if(!w->raw || block<1 || w->t->ne[0]%block)
            return dory_fail(m,"weight arena backend format unavailable; no fallback");
    }
    size_t available=0,total=0;
    if(!coli_cuda_mem_info(m->cuda_device,&available,&total))
        return dory_fail(m,"weight arena CUDA memory query failed");
    if(plan.bytes>available)return dory_fail(m,"weight arena insufficient VRAM; context/depth unchanged");
    m->cuda_weight_arena=coli_cuda_pipe_alloc(m->cuda_device,plan.bytes);
    if(!m->cuda_weight_arena)return dory_fail(m,"weight arena allocation failed; no fallback");
    m->cuda_weight_arena_device=m->cuda_device;
    m->cuda_weight_arena_bytes=plan.bytes;m->cuda_weight_tensor_bytes=plan.tensor_bytes;
    m->cuda_weight_arena_tensors=plan.tensors;
    size_t cursor=0;
    for(int i=0;i<n;i++) {
        DoryWeight *w=slots[i];size_t offset=0,bytes=0;
        if(dory_arena_advance(m,w,&cursor,&offset,&bytes) ||
           !coli_cuda_tensor_upload_at(&w->gpu,(uint8_t *)m->cuda_weight_arena+offset,
               bytes,w->raw,100+w->t->type,(int)w->t->ne[0],(int)w->t->ne[1],m->cuda_device))
            return dory_fail(m,"weight arena tensor upload failed; reload model; no fallback");
        if(coli_cuda_tensor_bytes(w->gpu)!=bytes)
            return dory_fail(m,"weight arena descriptor size mismatch; reload model; no fallback");
    }
    m->cuda_weight_arena_ready=1;return 0;
}
static void dory_device_weight_stats(const DoryModel *m,size_t *count,size_t *bytes) {
    if(m->cuda_weight_arena_ready) {
        *count=(size_t)m->cuda_weight_arena_tensors;*bytes=m->cuda_weight_tensor_bytes;
    } else coli_cuda_stats(m->cuda_device,count,bytes);
}
#endif
#endif
