/* AVX2 and FMA versions of the loops in vec.h. */
#include "vec.h"

#if defined(__x86_64__)
#include <immintrin.h>

#define TARGET __attribute__((target("avx2,fma")))

// ANCHOR: sum
/* Add up the eight lanes of v. */
TARGET static inline float sum_lanes(__m256 v)
{
    __m128 four = _mm_add_ps(_mm256_castps256_ps128(v),
                             _mm256_extractf128_ps(v, 1));
    __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_add_ss(two, _mm_movehdup_ps(two)));
}
// ANCHOR_END: sum

/* A mask that selects the first n lanes, n < 8. */
TARGET static inline __m256i first_lanes(size_t n)
{
    static const int ones[16] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    return _mm256_loadu_si256(
        (const __m256i *)(const void *)(ones + 8 - n));
}

// ANCHOR: dot
TARGET float tn_dot_avx2(const float *x, const float *y, size_t n)
{
    enum { ACC = 8, LANES = 8 };
    __m256 s[ACC];
    for (int a = 0; a < ACC; a++)
        s[a] = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + ACC * LANES <= n; i += ACC * LANES)
        for (int a = 0; a < ACC; a++)
            s[a] = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + a * LANES),
                                   _mm256_loadu_ps(y + i + a * LANES),
                                   s[a]);
    for (; i + LANES <= n; i += LANES)
        s[0] = _mm256_fmadd_ps(_mm256_loadu_ps(x + i),
                               _mm256_loadu_ps(y + i), s[0]);
    if (i < n) {
        __m256i m = first_lanes(n - i);
        s[0] = _mm256_fmadd_ps(_mm256_maskload_ps(x + i, m),
                               _mm256_maskload_ps(y + i, m), s[0]);
    }
    for (int half = ACC / 2; half > 0; half /= 2)
        for (int a = 0; a < half; a++)
            s[a] = _mm256_add_ps(s[a], s[a + half]);
    return sum_lanes(s[0]);
}
// ANCHOR_END: dot

// ANCHOR: axpy
TARGET void tn_axpy_avx2(float a, const float *x, float *y, size_t n)
{
    enum { AT_ONCE = 4, LANES = 8 };
    __m256 va = _mm256_set1_ps(a);
    size_t i = 0;
    for (; i + AT_ONCE * LANES <= n; i += AT_ONCE * LANES) {
        __m256 v[AT_ONCE];
        for (int u = 0; u < AT_ONCE; u++)
            v[u] = _mm256_fmadd_ps(va,
                                   _mm256_loadu_ps(x + i + u * LANES),
                                   _mm256_loadu_ps(y + i + u * LANES));
        for (int u = 0; u < AT_ONCE; u++)
            _mm256_storeu_ps(y + i + u * LANES, v[u]);
    }
    for (; i + LANES <= n; i += LANES)
        _mm256_storeu_ps(y + i,
                         _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i),
                                         _mm256_loadu_ps(y + i)));
    for (; i < n; i++)
        y[i] += a * x[i];
}
// ANCHOR_END: axpy
#endif
