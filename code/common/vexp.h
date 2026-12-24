/* exp for one vector of floats. Used by the loops in nn.c. */
#ifndef TN_VEXP_H
#define TN_VEXP_H

#include <stdint.h>
#include <string.h>

// ANCHOR: constants
/* exp(x) = 2^k * exp(r) with r = x - k * ln(2) and |r| <= ln(2) / 2.
   LN2_HI has so few bits that k * LN2_HI is exact, and LN2_LO is the
   rest. code/ch10/fit_exp.py finds C2 to C6. */
#define EXP_LOW (-104.0f) /* the result is 0 below */
#define EXP_HIGH 89.0f    /* and infinite above */
#define LOG2_E 0x1.715476p+0f
#define LN2_HI 0x1.63p-1f
#define LN2_LO (-0x1.bd0106p-13f)
#define C2 0x1.fffffcp-2f
#define C3 0x1.555492p-3f
#define C4 0x1.5558f2p-5f
#define C5 0x1.1239d4p-7f
#define C6 0x1.6a244cp-10f
/* Adding this rounds a float to an integer. The integer is in the last
   bits of the sum. */
#define ROUND 0x1.8p23f
// ANCHOR_END: constants

static inline float tn_float_of(uint32_t bits)
{
    float x;
    memcpy(&x, &bits, sizeof x);
    return x;
}

static inline uint32_t tn_bits_of(float x)
{
    uint32_t bits;
    memcpy(&bits, &x, sizeof bits);
    return bits;
}

// ANCHOR: scalar
static inline float tn_vexp_c(float x)
{
    x = x < EXP_LOW ? EXP_LOW : x > EXP_HIGH ? EXP_HIGH : x;
    float shifted = x * LOG2_E + ROUND;
    float k = shifted - ROUND;
    float r = (x - k * LN2_HI) - k * LN2_LO;
    float q = (((C6 * r + C5) * r + C4) * r + C3) * r + C2;
    float y = 1.0f + (r + r * r * q);
    /* 2^k in two halves: 2^128 and 2^-149 are not normal floats */
    int32_t n = (int32_t)(tn_bits_of(shifted) - tn_bits_of(ROUND));
    int32_t half = n / 2;
    return y * tn_float_of((uint32_t)(half + 127) << 23)
             * tn_float_of((uint32_t)(n - half + 127) << 23);
}
// ANCHOR_END: scalar

#if defined(__x86_64__)
#include <immintrin.h>
#define TN_AVX2 __attribute__((target("avx2,fma")))

// ANCHOR: avx2
TN_AVX2 static inline __m256 tn_vexp_avx2(__m256 x)
{
    const __m256 round = _mm256_set1_ps(ROUND);
    /* with a NaN, min and max return the second operand */
    x = _mm256_max_ps(_mm256_set1_ps(EXP_LOW), x);
    x = _mm256_min_ps(_mm256_set1_ps(EXP_HIGH), x);
    __m256 shifted = _mm256_fmadd_ps(x, _mm256_set1_ps(LOG2_E), round);
    __m256 k = _mm256_sub_ps(shifted, round);
    __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(LN2_HI), x);
    r = _mm256_fnmadd_ps(k, _mm256_set1_ps(LN2_LO), r);
    __m256 q = _mm256_set1_ps(C6);
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(C5));
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(C4));
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(C3));
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(C2));
    __m256 y = _mm256_fmadd_ps(_mm256_mul_ps(r, r), q, r);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i n = _mm256_sub_epi32(_mm256_castps_si256(shifted),
                                 _mm256_castps_si256(round));
    __m256i one = _mm256_set1_epi32(127);
    __m256i half = _mm256_srai_epi32(n, 1);
    __m256i rest = _mm256_sub_epi32(n, half);
    half = _mm256_slli_epi32(_mm256_add_epi32(half, one), 23);
    rest = _mm256_slli_epi32(_mm256_add_epi32(rest, one), 23);
    y = _mm256_mul_ps(y, _mm256_castsi256_ps(half));
    return _mm256_mul_ps(y, _mm256_castsi256_ps(rest));
}
// ANCHOR_END: avx2
#elif defined(__aarch64__)
#include <arm_neon.h>

static inline float32x4_t tn_vexp_neon(float32x4_t x)
{
    const float32x4_t round = vdupq_n_f32(ROUND);
    x = vmaxq_f32(x, vdupq_n_f32(EXP_LOW));
    x = vminq_f32(x, vdupq_n_f32(EXP_HIGH));
    float32x4_t shifted = vfmaq_n_f32(round, x, LOG2_E);
    float32x4_t k = vsubq_f32(shifted, round);
    float32x4_t r = vfmsq_n_f32(x, k, LN2_HI);
    r = vfmsq_n_f32(r, k, LN2_LO);
    float32x4_t q = vdupq_n_f32(C6);
    q = vfmaq_f32(vdupq_n_f32(C5), q, r);
    q = vfmaq_f32(vdupq_n_f32(C4), q, r);
    q = vfmaq_f32(vdupq_n_f32(C3), q, r);
    q = vfmaq_f32(vdupq_n_f32(C2), q, r);
    float32x4_t y = vfmaq_f32(r, vmulq_f32(r, r), q);
    y = vaddq_f32(y, vdupq_n_f32(1.0f));
    int32x4_t n = vsubq_s32(vreinterpretq_s32_f32(shifted),
                            vreinterpretq_s32_f32(round));
    int32x4_t half = vshrq_n_s32(n, 1), one = vdupq_n_s32(127);
    int32x4_t rest = vsubq_s32(n, half);
    half = vshlq_n_s32(vaddq_s32(half, one), 23);
    rest = vshlq_n_s32(vaddq_s32(rest, one), 23);
    y = vmulq_f32(y, vreinterpretq_f32_s32(half));
    return vmulq_f32(y, vreinterpretq_f32_s32(rest));
}
#endif

#endif
