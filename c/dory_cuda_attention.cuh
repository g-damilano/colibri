/* Dory device stages: FP32 pointwise/dot/value arithmetic, FP64 softmax sum.
 * Cache layout is head-major. Scores are reusable caller-owned device scratch.
 * Current-token K/V are read directly while their cache row is committed:
 * no cross-block dependency on the writer and no host KV staging.
 */
#ifndef COLI_DORY_CUDA_ATTENTION_CUH
#define COLI_DORY_CUDA_ATTENTION_CUH

__global__ static void dory_point_kernel(float *y, const float *a, const float *b,
                                        const float *sc, const float *tc, CcDoryPoint p) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)p.n) return;
    int col = (int)(i % p.width);
    float value = a[p.a_off + i], scale = sc[p.scale_off + col];
    if (p.mode == 0) value = __fmul_rn(value, scale);
    else if (p.mode == 1) {
        float g = __fmul_rn(value, scale);
        float u = __fmul_rn(b[p.b_off + i], tc[p.up_scale_off + col]);
        value = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.f, expf(-g))), u);
    } else {
        float gate = __fmul_rn(b[p.b_off + i], scale);
        value = __fdiv_rn(value, __fadd_rn(1.f, expf(-gate)));
    }
    y[p.y_off + i] = value;
}

__global__ static void dory_scores_kernel(const float *q, const float *k, const float *v,
        float *kc, float *vc, float *scores, CcDoryAttention p, int first, int visible) {
    extern __shared__ float query[];
    int h = blockIdx.x, kh = h / (p.heads / p.kv_heads);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int j = threadIdx.x; j < p.hd; j += 256)
        query[j] = q[p.q_off + (size_t)h * p.hd + j];
    if (!blockIdx.y && h % (p.heads / p.kv_heads) == 0) {
        size_t dst = ((size_t)kh * p.cap + p.position % p.cap) * p.hd;
        for (int j = threadIdx.x; j < p.hd; j += 256) {
            kc[p.kcache_off + dst + j] = k[p.k_off + (size_t)kh * p.hd + j];
            vc[p.vcache_off + dst + j] = v[p.v_off + (size_t)kh * p.hd + j];
        }
    }
    __syncthreads();
    int end = min(visible, ((int)blockIdx.y + 1) * 64);
    for (int index = (int)blockIdx.y * 64 + warp; index < end; index += 8) {
        int t = first + index;
        const float *key = t == p.position ? k + p.k_off + (size_t)kh * p.hd :
            kc + p.kcache_off + ((size_t)kh * p.cap + t % p.cap) * p.hd;
        float sum = 0.f;
        for (int j = lane; j < p.hd; j += 32)
            sum = __fadd_rn(sum, __fmul_rn(query[j], key[j]));
        for (int offset = 16; offset; offset >>= 1)
            sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, offset));
        if (!lane) scores[p.score_off + (size_t)h * p.cap + index] = __fdiv_rn(sum, p.sqrt_hd);
    }
}

__global__ static void dory_softmax_kernel(float *scores, CcDoryAttention p, int visible) {
    __shared__ float maxima[8], maximum, denominator;
    __shared__ double sums[8];
    float *row = scores + p.score_off + (size_t)blockIdx.x * p.cap;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float mx = -__int_as_float(0x7f800000);
    for (int t = threadIdx.x; t < visible; t += 256) mx = fmaxf(mx, row[t]);
    for (int offset = 16; offset; offset >>= 1)
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, offset));
    if (!lane) maxima[warp] = mx;
    __syncthreads();
    if (!warp) {
        mx = lane < 8 ? maxima[lane] : -__int_as_float(0x7f800000);
        for (int offset = 16; offset; offset >>= 1)
            mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, offset));
        if (!lane) maximum = mx;
    }
    __syncthreads();
    double sum = 0;
    for (int t = threadIdx.x; t < visible; t += 256) {
        float value = expf(__fsub_rn(row[t], maximum));
        row[t] = value; sum += (double)value;
    }
    sum = dory_cuda_sum(sum, sums);
    if (!threadIdx.x) denominator = (float)sum;
    __syncthreads();
    for (int t = threadIdx.x; t < visible; t += 256) row[t] = __fdiv_rn(row[t], denominator);
}

__global__ static void dory_values_kernel(const float *vc, const float *scores, float *out,
                                         CcDoryAttention p, int first, int visible) {
    int h = blockIdx.x, kh = h / (p.heads / p.kv_heads);
    int col = blockIdx.y * 256 + threadIdx.x;
    if (col >= p.hd) return;
    float value = 0.f;
    for (int index = 0; index < visible; index++) {
        int t = first + index;
        float probability = scores[p.score_off + (size_t)h * p.cap + index];
        float v = vc[p.vcache_off + ((size_t)kh * p.cap + t % p.cap) * p.hd + col];
        value = __fadd_rn(value, __fmul_rn(probability, v));
    }
    out[p.out_off + (size_t)h * p.hd + col] = value;
}

/* Exact same dot/reduction/value trees as the three-stage path. Each query
 * head owns its probabilities; current V is read directly, so grouped-query
 * heads never depend on another block's cache commit. Shared capacity is
 * bounded by the caller; longer contexts keep the original path. */
__global__ static void dory_attention_fused_kernel(const float *q,const float *k,const float *v,
        float *kc,float *vc,float *scores,float *out,CcDoryAttention p,int first,int visible) {
    extern __shared__ float storage[];
    float *query=storage,*row=storage+p.hd;
    __shared__ float maxima[8],maximum,denominator;
    __shared__ double sums[8];
    int h=blockIdx.x,kh=h/(p.heads/p.kv_heads);
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    for(int j=threadIdx.x;j<p.hd;j+=256)
        query[j]=q[p.q_off+(size_t)h*p.hd+j];
    if(h%(p.heads/p.kv_heads)==0) {
        size_t dst=((size_t)kh*p.cap+p.position%p.cap)*p.hd;
        for(int j=threadIdx.x;j<p.hd;j+=256) {
            kc[p.kcache_off+dst+j]=k[p.k_off+(size_t)kh*p.hd+j];
            vc[p.vcache_off+dst+j]=v[p.v_off+(size_t)kh*p.hd+j];
        }
    }
    __syncthreads();
    for(int index=warp;index<visible;index+=8) {
        int t=first+index;
        const float *key=t==p.position?k+p.k_off+(size_t)kh*p.hd:
            kc+p.kcache_off+((size_t)kh*p.cap+t%p.cap)*p.hd;
        float sum=0.f;
        for(int j=lane;j<p.hd;j+=32)
            sum=__fadd_rn(sum,__fmul_rn(query[j],key[j]));
        for(int offset=16;offset;offset>>=1)
            sum=__fadd_rn(sum,__shfl_down_sync(0xffffffffu,sum,offset));
        if(!lane)row[index]=__fdiv_rn(sum,p.sqrt_hd);
    }
    __syncthreads();
    float mx=-__int_as_float(0x7f800000);
    for(int t=threadIdx.x;t<visible;t+=256)mx=fmaxf(mx,row[t]);
    for(int offset=16;offset;offset>>=1)
        mx=fmaxf(mx,__shfl_down_sync(0xffffffffu,mx,offset));
    if(!lane)maxima[warp]=mx;
    __syncthreads();
    if(!warp) {
        mx=lane<8?maxima[lane]:-__int_as_float(0x7f800000);
        for(int offset=16;offset;offset>>=1)
            mx=fmaxf(mx,__shfl_down_sync(0xffffffffu,mx,offset));
        if(!lane)maximum=mx;
    }
    __syncthreads();
    double sum=0;
    for(int t=threadIdx.x;t<visible;t+=256) {
        float value=expf(__fsub_rn(row[t],maximum));
        row[t]=value;sum+=(double)value;
    }
    sum=dory_cuda_sum(sum,sums);
    if(!threadIdx.x)denominator=(float)sum;
    __syncthreads();
    for(int t=threadIdx.x;t<visible;t+=256) {
        float probability=__fdiv_rn(row[t],denominator);
        row[t]=probability;
        scores[p.score_off+(size_t)h*p.cap+t]=probability;
    }
    __syncthreads();
    for(int col=threadIdx.x;col<p.hd;col+=256) {
        float value=0.f;
        for(int index=0;index<visible;index++) {
            int t=first+index;
            float input=t==p.position?v[p.v_off+(size_t)kh*p.hd+col]:
                vc[p.vcache_off+((size_t)kh*p.cap+t%p.cap)*p.hd+col];
            value=__fadd_rn(value,__fmul_rn(row[index],input));
        }
        out[p.out_off+(size_t)h*p.hd+col]=value;
    }
}
#endif
