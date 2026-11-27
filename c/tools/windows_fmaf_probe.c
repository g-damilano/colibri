#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include "../fma_compat.h"

__attribute__((target("fma"), noinline))
static float hardware_fma(float a, float b, float c) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}

int main(void) {
    volatile float a = 0x1.cfdb7p+107f, b = 0x1.2988f8p-23f, c = 0x1.833486p+55f;
    float lib = fmaf(a, b, c), hw = hardware_fma(a, b, c), soft = coli_fmaf_rto(a, b, c);
    printf("libm=%a hardware=%a software=%a\n", lib, hw, soft);
    return hw != soft || lib != hw;
}
