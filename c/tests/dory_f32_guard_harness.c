/* CPU-only mocks: exercise incremental admission without CUDA allocations. */
#define COLI_CUDA
#include <assert.h>
#include "../dory.h"
#include "../tools/dory_f32_reference.h"

static size_t mock_free;
static int mock_query_ok=1, uploads;
int coli_cuda_mem_info(int device,size_t *available,size_t *total) {
    (void)device;*available=mock_free;*total=4096;return mock_query_ok;
}
int coli_cuda_tensor_upload(ColiCudaTensor **tensor,const void *weights,
                            const float *scales,int fmt,int in,int out,int device) {
    (void)device;assert(weights && !scales && !fmt && in==4 && out==2);
    *tensor=(ColiCudaTensor *)(uintptr_t)1;uploads++;return 1;
}
int main(void) {
    DoryModel *m=calloc(1,sizeof *m);assert(m);
    DoryF32Reference p={0};
    p.required_bytes=1024;p.embedding_bytes=64;p.linear_bytes=512;
    mock_free=959;assert(dory_ref_check_remaining(m,&p));
    mock_free=960;assert(!dory_ref_check_remaining(m,&p));
    p.uploaded_linear_bytes=512;
    mock_free=447;assert(dory_ref_check_remaining(m,&p));
    mock_free=448;assert(!dory_ref_check_remaining(m,&p));
    mock_query_ok=0;assert(dory_ref_check_remaining(m,&p));mock_query_ok=1;
    gguf_tensor tensor={0};tensor.type=GQ_F32;tensor.ne[0]=4;tensor.ne[1]=2;
    float source[8]={1,2,3,4,5,6,7,8},scratch[8]={0};
    DoryWeight w={0};w.t=&tensor;w.raw=(uint8_t *)source;
    p.required_bytes=256;p.embedding_bytes=64;p.linear_bytes=32;p.uploaded_linear_bytes=0;
    mock_free=191;
    assert(dory_ref_upload_weight(m,&w,scratch,&p) && !uploads && !w.gpu);
    mock_free=192;
    assert(!dory_ref_upload_weight(m,&w,scratch,&p) && uploads==1 && p.uploaded_linear_bytes==32);
    assert(!memcmp(source,scratch,sizeof source));
    assert(dory_ref_upload_weight(m,&w,scratch,&p) && uploads==1);
    /* Native-F32 precision admission does not depend on a particular GPU's
     * current GEMM dispatch threshold; serial/last-loop schedules stay valid. */
    m->layers=1;m->layer[0].q.t=&tensor;
#ifdef _WIN32
    assert(!_putenv("COLI_CUDA_F32T=1"));
#else
    assert(!setenv("COLI_CUDA_F32T","1",1));
#endif
    assert(!dory_device_precision_guard(m,1));
    assert(dory_device_precision_guard(m,8));
    assert(dory_device_precision_guard(m,16));
    m->last_loop=1;assert(!dory_device_precision_guard(m,64));m->last_loop=0;
#ifdef _WIN32
    assert(!_putenv("COLI_CUDA_F32T=0"));
#else
    assert(!setenv("COLI_CUDA_F32T","0",1));
#endif
    assert(!dory_device_precision_guard(m,64));
#ifdef _WIN32
    assert(!_putenv("COLI_CUDA_F32T="));
#else
    assert(!unsetenv("COLI_CUDA_F32T"));
#endif
    assert(dory_device_precision_guard(m,16));
    tensor.type=GQ_Q6_K;
    assert(!dory_device_precision_guard(m,64));
    tensor.type=GQ_F32;m->layer[0].q.t=NULL;m->output.t=&tensor;
    assert(!dory_device_precision_guard(m,64));
    free(m);puts("PASS incremental admission boundaries/query failure/no premature upload/fresh slots; no GPU allocations");
    return 0;
}
