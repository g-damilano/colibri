/* Dory's precision-preserving device normalization primitives.
 *
 * Products and pointwise operations round to FP32; reductions accumulate in
 * FP64, as dory.h. No activation/weight precision reduction. Dimensions and
 * epsilon are supplied by the validated caller, never checkpoint constants.
 * The future chain adapter must validate buffer extents and aliasing first.
 */
#ifndef COLI_DORY_CUDA_KERNELS_CUH
#define COLI_DORY_CUDA_KERNELS_CUH

#include <cuda_runtime.h>
#include <math.h>

/* Only lane zero's return is the block sum. The caller barriers before reusing
 * this shared storage. All threads participate, including out-of-width lanes. */
__device__ static double dory_cuda_sum(double value, double *warps) {
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (!lane) warps[warp] = value;
    __syncthreads();
    value = threadIdx.x < blockDim.x / 32 ? warps[threadIdx.x] : 0.0;
    if (!warp) for (int offset = 16; offset; offset >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    return value;
}

__device__ static float dory_cuda_inverse_norm(double sum, int width, float eps) {
    float mean = (float)(sum / (double)width);
    float denominator = __fadd_rn(mean, __fdiv_rn(eps, (float)width));
    return __fdiv_rn(1.f, __fsqrt_rn(denominator));
}

/* NV>0 keeps each lane's values in registers across the reduction. NV=0 is a
 * bounded-register fallback for unusually wide rows; it rereads the input
 * instead of allocating unbounded thread-local arrays/spilling them. */
template<int NV>
__global__ static void dory_cuda_norm_kernel(const float *x, float *y, int width,
                                            int x_stride, int y_stride, float eps) {
    __shared__ double warps[8];
    __shared__ float inverse, scale;
    const float *input = x + (size_t)blockIdx.x * x_stride;
    float *output = y + (size_t)blockIdx.x * y_stride;
    float values[NV ? NV : 1];
    (void)values; /* NV=0 uses the bounded-register reread path. */
    double sum = 0.0;
    if constexpr (NV > 0) {
        #pragma unroll
        for (int k = 0; k < NV; k++) {
            int col = threadIdx.x + 256 * k;
            values[k] = col < width ? input[col] : 0.f;
            sum += (double)__fmul_rn(values[k], values[k]);
        }
    } else {
        for (size_t col = threadIdx.x; col < (size_t)width; col += 256) {
            float value = input[col];
            sum += (double)__fmul_rn(value, value);
        }
    }
    sum = dory_cuda_sum(sum, warps);
    if (!threadIdx.x) {
        inverse = dory_cuda_inverse_norm(sum, width, eps);
        scale = __fdiv_rn(1.f, __fsqrt_rn((float)width));
    }
    __syncthreads();
    if constexpr (NV > 0) {
        #pragma unroll
        for (int k = 0; k < NV; k++) {
            int col = threadIdx.x + 256 * k;
            if (col < width) output[col] = __fmul_rn(__fmul_rn(values[k], inverse), scale);
        }
    } else {
        for (size_t col = threadIdx.x; col < (size_t)width; col += 256)
            output[col] = __fmul_rn(__fmul_rn(input[col], inverse), scale);
    }
}

/* Fuses residual/branch norms, alpha interpolation and output norm. Alpha is
 * the physical layer's precomputed fabs(alpha * (alpha_init / init_std)), using
 * the reference's exact multiplication grouping at upload time.
 * The register path never materializes the mixed activation in device memory.
 */
template<int NV>
__global__ static void dory_cuda_residual_kernel(const float *residual, const float *branch,
        const float *alpha, float *y, int width, int row_stride, float eps) {
    __shared__ double rw[8], bw[8];
    __shared__ float ri, bi, yi, scale;
    size_t base = (size_t)blockIdx.x * row_stride;
    float mixed[NV ? NV : 1];
    (void)mixed; /* NV=0 materializes its intermediate in the output buffer. */
    double rs = 0.0, bs = 0.0;
    for (size_t col = threadIdx.x; col < (size_t)width; col += 256) {
        float r = residual[base + col], b = branch[base + col];
        rs += (double)__fmul_rn(r, r);
        bs += (double)__fmul_rn(b, b);
    }
    rs = dory_cuda_sum(rs, rw);
    bs = dory_cuda_sum(bs, bw);
    if (!threadIdx.x) {
        ri = dory_cuda_inverse_norm(rs, width, eps);
        bi = dory_cuda_inverse_norm(bs, width, eps);
        scale = __fdiv_rn(1.f, __fsqrt_rn((float)width));
    }
    __syncthreads();
    double ys = 0.0;
    if constexpr (NV > 0) {
        #pragma unroll
        for (int k = 0; k < NV; k++) {
            int col = threadIdx.x + 256 * k;
            float value = 0.f;
            if (col < width) {
                float r = __fmul_rn(__fmul_rn(residual[base + col], ri), scale);
                float b = __fmul_rn(__fmul_rn(branch[base + col], bi), scale);
                value = __fadd_rn(r, __fmul_rn(__fsub_rn(b, r), alpha[col]));
            }
            mixed[k] = value;
            ys += (double)__fmul_rn(value, value);
        }
    } else {
        for (size_t col = threadIdx.x; col < (size_t)width; col += 256) {
            float r = __fmul_rn(__fmul_rn(residual[base + col], ri), scale);
            float b = __fmul_rn(__fmul_rn(branch[base + col], bi), scale);
            float value = __fadd_rn(r, __fmul_rn(__fsub_rn(b, r), alpha[col]));
            y[base + col] = value;
            ys += (double)__fmul_rn(value, value);
        }
    }
    ys = dory_cuda_sum(ys, rw);
    if (!threadIdx.x) yi = dory_cuda_inverse_norm(ys, width, eps);
    __syncthreads();
    if constexpr (NV > 0) {
        #pragma unroll
        for (int k = 0; k < NV; k++) {
            int col = threadIdx.x + 256 * k;
            if (col < width) y[base + col] = __fmul_rn(__fmul_rn(mixed[k], yi), scale);
        }
    } else {
        for (size_t col = threadIdx.x; col < (size_t)width; col += 256)
            y[base + col] = __fmul_rn(__fmul_rn(y[base + col], yi), scale);
    }
}

/* Unchecked low-level launch helpers for validated layouts. Block size is part
 * of the reduction contract; dimensions, capacity and alias validation belong
 * to the chain adapter, not to asynchronously executing kernels. */
static cudaError_t dory_cuda_norm_launch(const float *x, float *y, int rows, int width,
                                        int x_stride, int y_stride, float eps, cudaStream_t stream) {
    if (width <= 256) dory_cuda_norm_kernel<1><<<rows, 256, 0, stream>>>(x, y, width, x_stride, y_stride, eps);
    else if (width <= 1024) dory_cuda_norm_kernel<4><<<rows, 256, 0, stream>>>(x, y, width, x_stride, y_stride, eps);
    else if (width <= 4096) dory_cuda_norm_kernel<16><<<rows, 256, 0, stream>>>(x, y, width, x_stride, y_stride, eps);
    else if (width <= 8192) dory_cuda_norm_kernel<32><<<rows, 256, 0, stream>>>(x, y, width, x_stride, y_stride, eps);
    else dory_cuda_norm_kernel<0><<<rows, 256, 0, stream>>>(x, y, width, x_stride, y_stride, eps);
    return cudaGetLastError();
}

static cudaError_t dory_cuda_residual_launch(const float *r, const float *b, const float *a, float *y,
        int rows, int width, int stride, float eps, cudaStream_t stream) {
    if (width <= 256) dory_cuda_residual_kernel<1><<<rows, 256, 0, stream>>>(r, b, a, y, width, stride, eps);
    else if (width <= 1024) dory_cuda_residual_kernel<4><<<rows, 256, 0, stream>>>(r, b, a, y, width, stride, eps);
    else if (width <= 4096) dory_cuda_residual_kernel<16><<<rows, 256, 0, stream>>>(r, b, a, y, width, stride, eps);
    else if (width <= 8192) dory_cuda_residual_kernel<32><<<rows, 256, 0, stream>>>(r, b, a, y, width, stride, eps);
    else dory_cuda_residual_kernel<0><<<rows, 256, 0, stream>>>(r, b, a, y, width, stride, eps);
    return cudaGetLastError();
}
#endif
