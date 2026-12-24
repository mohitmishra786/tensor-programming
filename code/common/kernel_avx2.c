/* The kernel for AVX2 and FMA. */
#include "pack.h"

#if defined(__x86_64__)
#include <immintrin.h>

// ANCHOR: rows
/* Row y of the tile. Every sum has a name of its own, s00 to s51. */
#define ZERO(y) __m256 s##y##0 = _mm256_setzero_ps(), s##y##1 = s##y##0
#define ROW(y)                                                       \
    ay = _mm256_broadcast_ss(a + y);                                 \
    s##y##0 = _mm256_fmadd_ps(ay, b0, s##y##0);                      \
    s##y##1 = _mm256_fmadd_ps(ay, b1, s##y##1)
#define ADD(y)                                                       \
    _mm256_storeu_ps(c, _mm256_add_ps(_mm256_loadu_ps(c), s##y##0)); \
    _mm256_storeu_ps(c + 8,                                          \
                     _mm256_add_ps(_mm256_loadu_ps(c + 8), s##y##1)); \
    c += rs
// ANCHOR_END: rows

// ANCHOR: kernel
__attribute__((target("avx2,fma"))) void
tn_kernel_avx2(size_t k, const float *a, const float *b, float *c,
               ptrdiff_t rs)
{
    ZERO(0); ZERO(1); ZERO(2); ZERO(3); ZERO(4); ZERO(5);
    for (size_t p = 0; p < k; p++, a += 6, b += 16) {
        __m256 b0 = _mm256_loadu_ps(b), b1 = _mm256_loadu_ps(b + 8), ay;
        ROW(0); ROW(1); ROW(2); ROW(3); ROW(4); ROW(5);
    }
    ADD(0); ADD(1); ADD(2); ADD(3); ADD(4); ADD(5);
}
// ANCHOR_END: kernel
#endif
