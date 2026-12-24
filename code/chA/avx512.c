/* AVX-512: 32 registers with 16 floats, and masks */
#include "wide.h"

#if defined(__x86_64__)
#include <immintrin.h>
#include <string.h>

#define AVX512 __attribute__((target("avx512f")))

// ANCHOR: first
/* The mask for the first n of 16 lanes */
static inline __mmask16 first(size_t n)
{
    return (__mmask16)(n >= 16 ? 0xffff : (1u << n) - 1);
}
// ANCHOR_END: first

// ANCHOR: rows
#define ZERO(y) __m512 s##y##0 = _mm512_setzero_ps(), s##y##1 = s##y##0
#define ROW(y)                                                       \
    ay = _mm512_set1_ps(a[y]);                                       \
    s##y##0 = _mm512_fmadd_ps(ay, b0, s##y##0);                      \
    s##y##1 = _mm512_fmadd_ps(ay, b1, s##y##1)
/* Lanes without a bit in the mask are neither read nor written. */
#define ADD(y)                                                       \
    if (y < m) {                                                     \
        c0 = _mm512_maskz_loadu_ps(m0, c);                           \
        c1 = _mm512_maskz_loadu_ps(m1, c + 16);                      \
        _mm512_mask_storeu_ps(c, m0, _mm512_add_ps(c0, s##y##0));    \
        _mm512_mask_storeu_ps(c + 16, m1, _mm512_add_ps(c1, s##y##1)); \
        c += rs;                                                     \
    }
// ANCHOR_END: rows

// ANCHOR: kernel
AVX512 static void
run_avx512(size_t k, const float *a, const float *b, float *c,
           ptrdiff_t rs, size_t m, size_t n)
{
    __m512 b0, b1, ay, c0, c1;
    __mmask16 m0 = first(n), m1 = first(n > 16 ? n - 16 : 0);
    ZERO(0); ZERO(1); ZERO(2); ZERO(3); ZERO(4); ZERO(5); ZERO(6);
    ZERO(7); ZERO(8); ZERO(9); ZERO(10); ZERO(11); ZERO(12); ZERO(13);
    for (size_t p = 0; p < k; p++, a += 14, b += 32) {
        b0 = _mm512_loadu_ps(b);
        b1 = _mm512_loadu_ps(b + 16);
        ROW(0); ROW(1); ROW(2); ROW(3); ROW(4); ROW(5); ROW(6);
        ROW(7); ROW(8); ROW(9); ROW(10); ROW(11); ROW(12); ROW(13);
    }
    ADD(0) ADD(1) ADD(2) ADD(3) ADD(4) ADD(5) ADD(6)
    ADD(7) ADD(8) ADD(9) ADD(10) ADD(11) ADD(12) ADD(13)
}
// ANCHOR_END: kernel

size_t wide_kernels(wide_kernel list[2])
{
    if (!__builtin_cpu_supports("avx512f"))
        return 0;
    list[0] = (wide_kernel){ "AVX-512, 512 bits", 14, 32, run_avx512 };
    return 1;
}

size_t wide_lanes(void)
{
    return __builtin_cpu_supports("avx512f") ? 16 : 0;
}

// ANCHOR: dot
AVX512 static __m512 dot_start(const float *a, const float *b, size_t n)
{
    __m512 sum = _mm512_setzero_ps();
    for (size_t i = 0; i + 16 <= n; i += 16)
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),
                              _mm512_loadu_ps(b + i), sum);
    return sum;
}

AVX512 static float dot_mask(const float *a, const float *b, size_t n)
{
    __m512 sum = dot_start(a, b, n);
    size_t i = n / 16 * 16;
    __mmask16 rest = first(n - i);
    sum = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(rest, a + i),
                          _mm512_maskz_loadu_ps(rest, b + i), sum);
    return _mm512_reduce_add_ps(sum);
}
// ANCHOR_END: dot

AVX512 static float dot_rest(const float *a, const float *b, size_t n)
{
    float sum = _mm512_reduce_add_ps(dot_start(a, b, n));
    for (size_t i = n / 16 * 16; i < n; i++)
        sum += a[i] * b[i];
    return sum;
}

float wide_dot_mask(const float *a, const float *b, size_t n)
{
    return wide_lanes() ? dot_mask(a, b, n) : 0.0f;
}

float wide_dot_rest(const float *a, const float *b, size_t n)
{
    return wide_lanes() ? dot_rest(a, b, n) : 0.0f;
}

#define STEP(i) s##i = _mm512_fmadd_ps(vx, vy, s##i)
AVX512 static float peak(size_t steps, float x, float y)
{
    __m512 vx = _mm512_set1_ps(x), vy = _mm512_set1_ps(y);
    __m512 s0 = vx, s1 = vx, s2 = vx, s3 = vx, s4 = vx, s5 = vx;
    __m512 s6 = vx, s7 = vx, s8 = vx, s9 = vx, s10 = vx, s11 = vx;
    for (size_t i = 0; i < steps; i++) {
        STEP(0); STEP(1); STEP(2); STEP(3); STEP(4); STEP(5);
        STEP(6); STEP(7); STEP(8); STEP(9); STEP(10); STEP(11);
        /* so that the compiler keeps every step */
        __asm__ volatile("" : "+v"(vx), "+v"(vy));
    }
    s0 = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9 + s10 + s11;
    return _mm512_reduce_add_ps(s0);
}

float wide_peak(size_t steps, float x, float y)
{
    return wide_lanes() ? peak(steps, x, y) : 0.0f;
}
#endif
