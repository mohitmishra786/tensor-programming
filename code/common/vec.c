#include "vec.h"

// ANCHOR: plain
float tn_dot_c(const float *x, const float *y, size_t n)
{
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++)
        sum += x[i] * y[i];
    return sum;
}

void tn_axpy_c(float a, const float *restrict x, float *restrict y,
               size_t n)
{
    for (size_t i = 0; i < n; i++)
        y[i] += a * x[i];
}
// ANCHOR_END: plain

// ANCHOR: dispatch
float tn_dot(const float *x, const float *y, size_t n)
{
    switch (tn_current_isa()) {
#if defined(__x86_64__)
    case TN_ISA_AVX2:
        return tn_dot_avx2(x, y, n);
#elif defined(__aarch64__)
    case TN_ISA_NEON:
        return tn_dot_neon(x, y, n);
#endif
    default:
        return tn_dot_c(x, y, n);
    }
}
// ANCHOR_END: dispatch

void tn_axpy(float a, const float *x, float *y, size_t n)
{
    switch (tn_current_isa()) {
#if defined(__x86_64__)
    case TN_ISA_AVX2:
        tn_axpy_avx2(a, x, y, n);
        break;
#elif defined(__aarch64__)
    case TN_ISA_NEON:
        tn_axpy_neon(a, x, y, n);
        break;
#endif
    default:
        tn_axpy_c(a, x, y, n);
    }
}
