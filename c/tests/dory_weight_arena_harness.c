/* CPU mocks exercise descriptor/arena lifetime; no CUDA allocation occurs. */
#define COLI_CUDA
#include <assert.h>
#include "../dory.h"
struct ColiCudaTensor { void *data; size_t bytes; };
static void *arena;
static int allocations,uploads,live_descriptors,releases,shutdowns,fail_at;
const ColiCudaChainOps *coli_cuda_chain_ops(void) {return NULL;}
void coli_cuda_shutdown(void) {assert(!arena && !live_descriptors);shutdowns++;}
int coli_cuda_mem_info(int device,size_t *available,size_t *total) {
    (void)device;*available=1u<<20;*total=1u<<20;return 1;
}
int coli_cuda_block_elems(int fmt) {return fmt==130?32:0;}
void *coli_cuda_pipe_alloc(int device,size_t bytes) {
    (void)device;assert(!arena);allocations++;return arena=malloc(bytes);
}
void coli_cuda_pipe_free(int device,void *pointer) {
    assert(device==0 && pointer==arena && !live_descriptors);
    free(arena);arena=NULL;releases++;
}
int coli_cuda_tensor_upload_at(ColiCudaTensor **tensor,void *dev,size_t cap,
                               const void *weights,int fmt,int in,int out,int device) {
    (void)device;assert(!*tensor && fmt==130 && in%32==0);
    uploads++;if(uploads==fail_at)return 0;
    size_t bytes=(size_t)in*out*2;assert(cap==bytes);
    memcpy(dev,weights,bytes);
    *tensor=malloc(sizeof **tensor);assert(*tensor);
    (*tensor)->data=dev;(*tensor)->bytes=bytes;live_descriptors++;return 1;
}
size_t coli_cuda_tensor_bytes(const ColiCudaTensor *tensor) {return tensor->bytes;}
void coli_cuda_tensor_free(ColiCudaTensor *tensor) {
    assert(arena && live_descriptors>0);free(tensor);live_descriptors--;
}
void coli_cuda_stats(int device,size_t *count,size_t *bytes) {
    (void)device;*count=0;*bytes=0; /* borrowed views are not owned-backend counters */
}
static void reset_mock(void) {
    assert(!arena && !live_descriptors);
    allocations=uploads=releases=shutdowns=fail_at=0;
}
static DoryModel *load(const char *path,int loops,int cache) {
    DoryModel *m=calloc(1,sizeof *m);
    assert(m && !dory_model_load(m,path,loops,cache?"last_loop":"per_loop"));
    m->cuda_enabled=m->cuda_resident=m->cuda_weight_arena_requested=1;return m;
}
int main(int argc,char **argv) {
    if(argc!=2)return 2;
    for(int loops=1;loops<=4;loops++)for(int cache=0;cache<2;cache++) {
        reset_mock();DoryModel *m=load(argv[1],loops,cache);DoryWeightArenaPlan p;
        assert(!dory_weight_arena_plan(m,&p));
        assert(p.tensors==26 && p.tensor_bytes==62464 && p.bytes==62464);
        assert(!dory_device_prepare_weight_arena(m));
        assert(m->cuda_weight_arena_ready && allocations==1 && uploads==26);
        assert(!dory_device_prepare_weight_arena(m) && allocations==1 && uploads==26);
        m->cuda_device=1;
        assert(dory_device_prepare_weight_arena(m) && allocations==1);
        DoryWeight *slots[DORY_WEIGHT_SLOTS];int n=dory_weight_slots(m,slots);
        for(int i=0;i<n;i++) {
            assert(!memcmp(slots[i]->raw,slots[i]->gpu->data,slots[i]->gpu->bytes));
            size_t offset=(uintptr_t)slots[i]->gpu->data-(uintptr_t)arena;
            assert(offset%256==0 && offset+slots[i]->gpu->bytes<=m->cuda_weight_arena_bytes);
        }
        size_t count=0,bytes=0;dory_device_weight_stats(m,&count,&bytes);
        assert(count==26 && bytes==62464);
        dory_model_free(m);free(m);assert(releases==1 && shutdowns==1);
    }
    reset_mock();DoryModel *m=load(argv[1],4,0);fail_at=2;
    assert(dory_device_prepare_weight_arena(m) && !m->cuda_weight_arena_ready);
    assert(dory_device_prepare_weight_arena(m) && uploads==2 && allocations==1);
    dory_model_free(m);free(m);assert(releases==1 && shutdowns==1);
    reset_mock();m=load(argv[1],4,0);
    m->embedding.gpu=(ColiCudaTensor *)(uintptr_t)1;
    assert(dory_device_prepare_weight_arena(m) && !allocations);
    m->embedding.gpu=NULL;dory_model_free(m);free(m);
    reset_mock();m=load(argv[1],4,0);
    gguf_tensor bad=*m->embedding.t;bad.type=GQ_F32;m->embedding.t=&bad;
    assert(dory_device_prepare_weight_arena(m) && !allocations);
    dory_model_free(m);free(m);
    DoryModel *overflow=calloc(1,sizeof *overflow);assert(overflow);overflow->layers=1;
    gguf_tensor large={0};large.n_dims=2;large.type=GQ_F16;
    large.ne[0]=(int64_t)INT_MAX-31;large.ne[1]=INT_MAX;
    large.nbytes=large.ne[0]*2*large.ne[1];
    overflow->embedding.t=overflow->output.t=overflow->layer[0].q.t=&large;
    DoryWeightArenaPlan plan;assert(dory_weight_arena_plan(overflow,&plan));free(overflow);
    DoryModel *padding=calloc(1,sizeof *padding);assert(padding);padding->layers=1;
    gguf_tensor short_row={0};short_row.n_dims=2;short_row.type=GQ_Q4_0;
    short_row.ne[0]=32;short_row.ne[1]=3;short_row.nbytes=54;
    padding->embedding.t=padding->output.t=&short_row;
    assert(!dory_weight_arena_plan(padding,&plan));
    assert(plan.tensors==2 && plan.tensor_bytes==120 && plan.bytes==316);
    short_row.ne[0]=31;
    assert(dory_weight_arena_plan(padding,&plan));
    short_row.ne[0]=32;short_row.nbytes=53;
    assert(dory_weight_arena_plan(padding,&plan));free(padding);
    puts("PASS arena: 8 depth/cache plans, exact bytes, reuse, partial failure, ownership order, fresh slots, native-F32 refusal, overflow; no GPU allocations");
    return 0;
}
