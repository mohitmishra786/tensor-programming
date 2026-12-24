/* The first version of the kernel, with the sums in an array. */
#include "auto.h"

#if defined(__x86_64__)
#include <immintrin.h>

// ANCHOR: arrays
__attribute__((target("avx2,fma"))) void
kernel_arrays(size_t k, const float *a, const float *b, float *c,
              ptrdiff_t rs)
{
    enum { MR = 6, NR = 16 };
    __m256 s[MR][2]; /* 12 registers */
    for (int y = 0; y < MR; y++)
        s[y][0] = s[y][1] = _mm256_setzero_ps();
    for (size_t p = 0; p < k; p++, a += MR, b += NR) {
        __m256 b0 = _mm256_loadu_ps(b); /* 2 registers */
        __m256 b1 = _mm256_loadu_ps(b + 8);
        for (int y = 0; y < MR; y++) {
            __m256 ay = _mm256_broadcast_ss(a + y); /* 1 register */
            s[y][0] = _mm256_fmadd_ps(ay, b0, s[y][0]);
            s[y][1] = _mm256_fmadd_ps(ay, b1, s[y][1]);
        }
    }
    for (int y = 0; y < MR; y++, c += rs) {
        __m256 c0 = _mm256_loadu_ps(c), c1 = _mm256_loadu_ps(c + 8);
        _mm256_storeu_ps(c, _mm256_add_ps(c0, s[y][0]));
        _mm256_storeu_ps(c + 8, _mm256_add_ps(c1, s[y][1]));
    }
}
// ANCHOR_END: arrays
#elif defined(__aarch64__)
#include <arm_neon.h>

void kernel_arrays(size_t k, const float *a, const float *b, float *c,
                   ptrdiff_t rs)
{
    enum { MR = 8, V = 3, NR = 4 * V };
    float32x4_t s[MR][V];
    for (int y = 0; y < MR; y++)
        for (int x = 0; x < V; x++)
            s[y][x] = vdupq_n_f32(0.0f);
    for (size_t p = 0; p < k; p++, a += MR, b += NR) {
        float32x4_t bx[V];
        for (int x = 0; x < V; x++)
            bx[x] = vld1q_f32(b + 4 * x);
        for (int y = 0; y < MR; y++) {
            float32x4_t ay = vdupq_n_f32(a[y]);
            for (int x = 0; x < V; x++)
                s[y][x] = vfmaq_f32(s[y][x], ay, bx[x]);
        }
    }
    for (int y = 0; y < MR; y++, c += rs)
        for (int x = 0; x < V; x++)
            vst1q_f32(c + 4 * x, vaddq_f32(vld1q_f32(c + 4 * x),
                                           s[y][x]));
}
#endif
