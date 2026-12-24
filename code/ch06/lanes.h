/* One name for the same operation on both instruction sets, so that a
   measurement runs the same loop everywhere. */
#ifndef CH06_LANES_H
#define CH06_LANES_H

#include <stddef.h>
#include <string.h>

// ANCHOR: lanes
#if defined(__x86_64__)
#include <immintrin.h>
#define TARGET __attribute__((target("avx2,fma")))
typedef __m256 vec;
enum { LANES = 8 };
#define SET1(x) _mm256_set1_ps(x)
#define LOAD(p) _mm256_loadu_ps(p)
#define STORE(p, v) _mm256_storeu_ps(p, v)
#define ADD(a, b) _mm256_add_ps(a, b)
#define MAX(a, b) _mm256_max_ps(a, b)
#define FMA(s, x, y) _mm256_fmadd_ps(x, y, s) /* s + x * y */
#elif defined(__aarch64__)
#include <arm_neon.h>
#define TARGET
typedef float32x4_t vec;
enum { LANES = 4 };
#define SET1(x) vdupq_n_f32(x)
#define LOAD(p) vld1q_f32(p)
#define STORE(p, v) vst1q_f32(p, v)
#define ADD(a, b) vaddq_f32(a, b)
#define MAX(a, b) vmaxq_f32(a, b)
#define FMA(s, x, y) vfmaq_f32(s, x, y) /* s + x * y */
#endif
// ANCHOR_END: lanes

/* The sum of all lanes, slow and simple. */
TARGET static inline float sum_all(vec v)
{
    float lane[LANES], sum = 0.0f;
    STORE(lane, v);
    for (int l = 0; l < LANES; l++)
        sum += lane[l];
    return sum;
}

// ANCHOR: part
/* Load n < LANES floats, and zeros for the rest. */
TARGET static inline vec load_part(const float *p, size_t n)
{
#if defined(__x86_64__)
    static const int mask[16] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    __m256i m = _mm256_loadu_si256(
        (const __m256i *)(const void *)(mask + LANES - n));
    return _mm256_maskload_ps(p, m);
#else
    float lane[LANES] = { 0.0f };
    memcpy(lane, p, n * sizeof *p);
    return LOAD(lane);
#endif
}
// ANCHOR_END: part

#endif
