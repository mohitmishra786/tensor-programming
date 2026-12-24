/* The dot product of int8 vectors, with the instructions of several
   generations of processors. */
#include "cpu.h"
#include "quant.h"

// ANCHOR: plain
static int32_t dot_c(const int8_t *a, const int8_t *b, size_t n)
{
    int32_t sum = 0;
    for (size_t i = 0; i < n; i++)
        sum += a[i] * b[i];
    return sum;
}
// ANCHOR_END: plain

#if defined(__x86_64__)
#include <immintrin.h>

#define AVX2 __attribute__((target("avx2")))
#define VNNI __attribute__((target("avx2,avx512vnni,avx512vl")))

AVX2 static inline __m256i load(const int8_t *p)
{
    return _mm256_loadu_si256((const __m256i *)(const void *)p);
}

AVX2 static inline int32_t sum_lanes(__m256i v)
{
    __m128i four = _mm_add_epi32(_mm256_castsi256_si128(v),
                                 _mm256_extracti128_si256(v, 1));
    __m128i two = _mm_add_epi32(four, _mm_shuffle_epi32(four, 0x4e));
    return _mm_cvtsi128_si32(
        _mm_add_epi32(two, _mm_shuffle_epi32(two, 0xb1)));
}

// ANCHOR: avx2
/* s + the products of 32 pairs. maddubs wants one unsigned operand, so
   the sign of a moves to b. */
AVX2 static inline __m256i step_avx2(__m256i s, __m256i a, __m256i b)
{
    __m256i two = _mm256_maddubs_epi16(_mm256_abs_epi8(a),
                                       _mm256_sign_epi8(b, a));
    __m256i four = _mm256_madd_epi16(two, _mm256_set1_epi16(1));
    return _mm256_add_epi32(s, four);
}
// ANCHOR_END: avx2

// ANCHOR: vnni
VNNI static inline __m256i step_vnni(__m256i s, __m256i a, __m256i b)
{
    return _mm256_dpbusd_epi32(s, _mm256_abs_epi8(a),
                               _mm256_sign_epi8(b, a));
}
// ANCHOR_END: vnni

// ANCHOR: loop
#define DOT(name, target, step)                                        \
    target static int32_t name(const int8_t *a, const int8_t *b,       \
                               size_t n)                               \
    {                                                                  \
        __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;\
        size_t i = 0;                                                  \
        for (; i + 128 <= n; i += 128) {                               \
            s0 = step(s0, load(a + i), load(b + i));                   \
            s1 = step(s1, load(a + i + 32), load(b + i + 32));         \
            s2 = step(s2, load(a + i + 64), load(b + i + 64));         \
            s3 = step(s3, load(a + i + 96), load(b + i + 96));         \
        }                                                              \
        for (; i + 32 <= n; i += 32)                                   \
            s0 = step(s0, load(a + i), load(b + i));                   \
        s0 = _mm256_add_epi32(_mm256_add_epi32(s0, s1),                \
                              _mm256_add_epi32(s2, s3));               \
        return sum_lanes(s0) + dot_c(a + i, b + i, n - i);             \
    }
// ANCHOR_END: loop
DOT(dot_avx2, AVX2, step_avx2)
DOT(dot_vnni, VNNI, step_vnni)

#elif defined(__aarch64__)
#include <arm_neon.h>

// ANCHOR: neon
/* s + the products of 16 pairs, without sdot. A product fits in 16
   bits, and vpadalq adds neighbours into the 32-bit lanes of s. */
static inline int32x4_t step_neon(int32x4_t s, int8x16_t a, int8x16_t b)
{
    s = vpadalq_s16(s, vmull_s8(vget_low_s8(a), vget_low_s8(b)));
    return vpadalq_s16(s, vmull_high_s8(a, b));
}
// ANCHOR_END: neon

#define NEON
#define DOTPROD __attribute__((target("+dotprod")))
#define DOT(name, target, step)                                        \
    target static int32_t name(const int8_t *a, const int8_t *b,       \
                               size_t n)                               \
    {                                                                  \
        int32x4_t s[8];                                                \
        for (int u = 0; u < 8; u++)                                    \
            s[u] = vdupq_n_s32(0);                                     \
        size_t i = 0;                                                  \
        for (; i + 128 <= n; i += 128)                                 \
            for (int u = 0; u < 8; u++)                                \
                s[u] = step(s[u], vld1q_s8(a + i + 16 * u),            \
                            vld1q_s8(b + i + 16 * u));                 \
        for (; i + 16 <= n; i += 16)                                   \
            s[0] = step(s[0], vld1q_s8(a + i), vld1q_s8(b + i));       \
        for (int u = 1; u < 8; u++)                                    \
            s[0] = vaddq_s32(s[0], s[u]);                              \
        return vaddvq_s32(s[0]) + dot_c(a + i, b + i, n - i);          \
    }
DOT(dot_neon, NEON, step_neon)
DOT(dot_sdot, DOTPROD, vdotq_s32)
#endif

// ANCHOR: ways
size_t tn_dot_i8_ways(tn_dot_i8_way way[4])
{
    size_t n = 0;
    way[n++] = (tn_dot_i8_way){ "plain C", dot_c };
#if defined(__x86_64__)
    if (tn_best_isa() == TN_ISA_AVX2)
        way[n++] = (tn_dot_i8_way){ "maddubs", dot_avx2 };
    if (tn_cpu_features().vnni)
        way[n++] = (tn_dot_i8_way){ "vpdpbusd", dot_vnni };
#elif defined(__aarch64__)
    way[n++] = (tn_dot_i8_way){ "smull", dot_neon };
    if (tn_cpu_features().dotprod)
        way[n++] = (tn_dot_i8_way){ "sdot", dot_sdot };
#endif
    return n;
}
// ANCHOR_END: ways

tn_dot_i8_fn *tn_current_dot_i8(void)
{
    tn_dot_i8_way way[4];
    size_t count = tn_dot_i8_ways(way);
    return way[tn_current_isa() == TN_ISA_C ? 0 : count - 1].dot;
}

int32_t tn_dot_i8(const int8_t *a, const int8_t *b, size_t n)
{
    return tn_current_dot_i8()(a, b, n);
}
