/* Standalone device execution of the Dory-specific primitives, not yet wired
 * into the runtime. Existing packed GEMM/attention stay in cuda_chain.cu. */
#include "../dory_cuda_kernels.cuh"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>

static int failures;
static void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(error));
        std::exit(2);
    }
}

static void reference_norm(float *x, int width, float eps) {
    double sum = 0;
    for (int col = 0; col < width; col++) sum += (double)(x[col] * x[col]);
    float inverse = 1.f / sqrtf((float)(sum / width) + eps / width);
    float scale = 1.f / sqrtf((float)width);
    for (int col = 0; col < width; col++) { x[col] *= inverse; x[col] *= scale; }
}

static void compare(const std::vector<float> &actual, const std::vector<float> &expected,
                    int rows, int width, int stride, const char *operation) {
    double max_error = 0;
    size_t changed_bits = 0;
    for (size_t i = 0; i < actual.size(); i++) {
        double error = std::fabs((double)actual[i] - expected[i]);
        if (!std::isfinite(actual[i]) || error > 1e-7) {
            std::fprintf(stderr, "FAIL %s rows=%d width=%d offset=%zu got=%.9g expected=%.9g\n",
                         operation, rows, width, i, actual[i], expected[i]);
            failures++;
            return;
        }
        if (error > max_error) max_error = error;
        if (std::memcmp(&actual[i], &expected[i], sizeof(float))) changed_bits++;
        /* Padding belongs to the caller; it must be unchanged exactly. */
        if ((int)(i % stride) >= width && actual[i] != expected[i]) failures++;
    }
    std::printf("PASS %s rows=%d width=%d max_error=%.9g different_float_bits=%zu\n",
                operation, rows, width, max_error, changed_bits);
}

int main(void) {
    int cases = 0;
    for (int width : {1, 7, 8, 32, 63, 64, 128, 256, 257, 1024, 1025,
                      2560, 4096, 4097, 7168, 8192, 8193, 16384, 65536, 1048576}) {
        for (int rows : {1, 3, 32}) {
            if (width == 1048576 && rows != 1) continue; /* bounded large-row fixture cost */
            int stride = width + 5;
            size_t count = (size_t)rows * stride, bytes = count * sizeof(float);
            std::vector<float> r(count), b(count), alpha(width), expected(count), actual(count);
            for (int row = 0; row < rows; row++) for (int col = 0; col < stride; col++) {
                size_t i = (size_t)row * stride + col;
                r[i] = col < width ? (float)((int)(i % 113) - 56) / 31.f : -123.f;
                b[i] = col < width ? (float)((int)(i % 71) - 35) / 19.f : -123.f;
                if (row == 1 && col < width) { r[i] = 0.f; b[i] = 0.f; }
                if (row == 2 && col < width) { r[i] *= 1e-15f; b[i] *= 1e-15f; }
            }
            for (int col = 0; col < width; col++) alpha[col] = .1f + (col % 7) * .03f;
            float *dr, *db, *da, *dy;
            check(cudaMalloc(&dr, bytes)); check(cudaMalloc(&db, bytes));
            check(cudaMalloc(&da, (size_t)width * sizeof(float))); check(cudaMalloc(&dy, bytes));
            check(cudaMemcpy(dr, r.data(), bytes, cudaMemcpyHostToDevice));
            check(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));
            check(cudaMemcpy(da, alpha.data(), (size_t)width * sizeof(float), cudaMemcpyHostToDevice));
            expected = r;
            for (int row = 0; row < rows; row++) reference_norm(expected.data() + (size_t)row * stride, width, 1e-6f);
            check(dory_cuda_norm_launch(dr, dr, rows, width, stride, stride, 1e-6f, 0));
            check(cudaMemcpy(actual.data(), dr, bytes, cudaMemcpyDeviceToHost));
            compare(actual, expected, rows, width, stride, "norm-in-place");
            check(cudaMemcpy(dr, r.data(), bytes, cudaMemcpyHostToDevice));
            std::vector<float> rn = r, bn = b;
            for (int row = 0; row < rows; row++) {
                size_t base = (size_t)row * stride;
                reference_norm(rn.data() + base, width, 1e-6f);
                reference_norm(bn.data() + base, width, 1e-6f);
                for (int col = 0; col < width; col++)
                    expected[base + col] = rn[base + col] + (bn[base + col] - rn[base + col]) * alpha[col];
                reference_norm(expected.data() + base, width, 1e-6f);
            }
            check(cudaMemcpy(dy, r.data(), bytes, cudaMemcpyHostToDevice));
            check(dory_cuda_residual_launch(dr, db, da, dy, rows, width, stride, 1e-6f, 0));
            check(cudaMemcpy(actual.data(), dy, bytes, cudaMemcpyDeviceToHost));
            compare(actual, expected, rows, width, stride, "fused-residual");
            check(dory_cuda_residual_launch(dr, db, da, dr, rows, width, stride, 1e-6f, 0));
            check(cudaMemcpy(actual.data(), dr, bytes, cudaMemcpyDeviceToHost));
            compare(actual, expected, rows, width, stride, "fused-residual-in-place");
            check(cudaFree(dr)); check(cudaFree(db)); check(cudaFree(da)); check(cudaFree(dy));
            cases += 3;
        }
    }
    std::printf("DORY_CUDA_PRIMITIVES cases=%d failures=%d\n", cases, failures);
    return failures ? 1 : 0;
}
