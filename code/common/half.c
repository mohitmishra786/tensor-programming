#include "half.h"

#include <string.h>

static uint32_t bits_of(float x)
{
    uint32_t b;
    memcpy(&b, &x, sizeof b);
    return b;
}

static float float_of(uint32_t b)
{
    float x;
    memcpy(&x, &b, sizeof x);
    return x;
}

// ANCHOR: bf16
/* bfloat16 is the upper half of an f32. */
uint16_t tn_to_bf16(float x)
{
    uint32_t b = bits_of(x);
    if ((b & 0x7fffffff) > 0x7f800000)
        return (uint16_t)(b >> 16 | 0x40); /* a NaN stays a NaN */
    /* add just under half a step, or half if the last bit is 1 */
    return (uint16_t)((b + 0x7fff + (b >> 16 & 1)) >> 16);
}

float tn_from_bf16(uint16_t h)
{
    return float_of((uint32_t)h << 16);
}
// ANCHOR_END: bf16

// ANCHOR: f16
/* Half precision has a shorter exponent. The processor does the hard
   part: a multiplication rounds correctly, also below 2^-14. */
uint16_t tn_to_f16(float x)
{
    uint32_t b = bits_of(x), sign = b >> 16 & 0x8000;
    b &= 0x7fffffff;
    if (b > 0x7f800000)
        return (uint16_t)(sign | 0x7e00);
    if (b >= 0x477ff000) /* 65520 and more are infinite */
        return (uint16_t)(sign | 0x7c00);
    if (b < 0x38800000) { /* below 2^-14 the steps are 2^-24 */
        float steps = float_of(b) + 0.5f;
        return (uint16_t)(sign | (bits_of(steps) - 0x3f000000));
    }
    b -= 112u << 23; /* exponents count from 15 and not from 127 */
    return (uint16_t)(sign | ((b + 0xfff + (b >> 13 & 1)) >> 13));
}

float tn_from_f16(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, rest = h & 0x7fff;
    if (rest >= 0x7c00)
        return float_of(sign | 0x7f800000 | rest << 13);
    if (rest < 0x400)
        return float_of(sign | bits_of((float)rest * 0x1p-24f));
    return float_of(sign | ((rest << 13) + (112u << 23)));
}
// ANCHOR_END: f16

/* f32 to 16 bits or back, for one row. */
static void convert_row(char *to, tn_dtype t, const char *from,
                        tn_dtype f, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        float x;
        uint16_t h;
        if (f == TN_F32) {
            memcpy(&x, from + 4 * i, 4);
            h = t == TN_F16 ? tn_to_f16(x) : tn_to_bf16(x);
            memcpy(to + 2 * i, &h, 2);
        } else {
            memcpy(&h, from + 2 * i, 2);
            x = f == TN_F16 ? tn_from_f16(h) : tn_from_bf16(h);
            memcpy(to + 4 * i, &x, 4);
        }
    }
}

tn_status tn_convert(tn_tensor *to, const tn_tensor *from)
{
    if (to == NULL || from == NULL || to->ndim != 2 || from->ndim != 2
        || (to->dtype == TN_F32) == (from->dtype == TN_F32)
        || to->dtype == TN_I8 || from->dtype == TN_I8)
        return TN_ERR_ARG;
    size_t rows = to->shape[0], cols = to->shape[1];
    if (from->shape[0] != rows || from->shape[1] != cols)
        return TN_ERR_SHAPE;
    if (cols > 1 && (to->stride[1] != 1 || from->stride[1] != 1))
        return TN_ERR_STRIDE;
    for (size_t i = 0; i < rows; i++)
        convert_row((char *)to->data + (ptrdiff_t)i * to->stride[0]
                        * (ptrdiff_t)tn_dtype_size(to->dtype),
                    to->dtype,
                    (const char *)from->data + (ptrdiff_t)i
                        * from->stride[0]
                        * (ptrdiff_t)tn_dtype_size(from->dtype),
                    from->dtype, cols);
    return TN_OK;
}

#if defined(__x86_64__)
#include <immintrin.h>
#define TARGET __attribute__((target("avx2,fma,f16c")))
typedef __m256 vector;
enum { LANES = 8 };
#define ZERO _mm256_setzero_ps()
#define LOAD(p) _mm256_loadu_ps(p)
#define FMA(s, a, b) _mm256_fmadd_ps(a, b, s)
#define ADD(a, b) _mm256_add_ps(a, b)

// ANCHOR: widen
TARGET static inline __m256 widen_f16(const uint16_t *p)
{
    return _mm256_cvtph_ps(
        _mm_loadu_si128((const __m128i *)(const void *)p));
}

TARGET static inline __m256 widen_bf16(const uint16_t *p)
{
    __m128i h = _mm_loadu_si128((const __m128i *)(const void *)p);
    return _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
}
// ANCHOR_END: widen

TARGET static inline float sum_lanes(__m256 v)
{
    float x[8];
    _mm256_storeu_ps(x, v);
    return ((x[0] + x[4]) + (x[2] + x[6]))
           + ((x[1] + x[5]) + (x[3] + x[7]));
}
#elif defined(__aarch64__)
#include <arm_neon.h>
#define TARGET
typedef float32x4_t vector;
enum { LANES = 4 };
#define ZERO vdupq_n_f32(0.0f)
#define LOAD(p) vld1q_f32(p)
#define FMA(s, a, b) vfmaq_f32(s, a, b)
#define ADD(a, b) vaddq_f32(a, b)

static inline float32x4_t widen_f16(const uint16_t *p)
{
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}
static inline float32x4_t widen_bf16(const uint16_t *p)
{
    return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16));
}
static inline float sum_lanes(float32x4_t v)
{
    return vaddvq_f32(v);
}
#endif

// ANCHOR: dot
/* The loop of tn_dot, with one more instruction after each load. */
#define DOT(name, widen, from)                                         \
    TARGET static float name(const uint16_t *w, const float *x,        \
                             size_t n)                                 \
    {                                                                  \
        enum { ACC = 8 };                                              \
        vector s[ACC];                                                 \
        for (int a = 0; a < ACC; a++)                                  \
            s[a] = ZERO;                                               \
        size_t i = 0;                                                  \
        for (; i + ACC * LANES <= n; i += ACC * LANES)                 \
            for (int a = 0; a < ACC; a++)                              \
                s[a] = FMA(s[a], widen(w + i + a * LANES),             \
                           LOAD(x + i + a * LANES));                   \
        for (; i + LANES <= n; i += LANES)                             \
            s[0] = FMA(s[0], widen(w + i), LOAD(x + i));               \
        for (int half = ACC / 2; half > 0; half /= 2)                  \
            for (int a = 0; a < half; a++)                             \
                s[a] = ADD(s[a], s[a + half]);                         \
        float sum = sum_lanes(s[0]);                                   \
        for (; i < n; i++)                                             \
            sum += from(w[i]) * x[i];                                  \
        return sum;                                                    \
    }
// ANCHOR_END: dot

#if defined(__x86_64__) || defined(__aarch64__)
DOT(vector_f16, widen_f16, tn_from_f16)
DOT(vector_bf16, widen_bf16, tn_from_bf16)
#endif

float tn_dot_f16(const uint16_t *w, const float *x, size_t n)
{
#if defined(__x86_64__) || defined(__aarch64__)
    if (tn_current_isa() != TN_ISA_C)
        return vector_f16(w, x, n);
#endif
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++)
        sum += tn_from_f16(w[i]) * x[i];
    return sum;
}

float tn_dot_bf16(const uint16_t *w, const float *x, size_t n)
{
#if defined(__x86_64__) || defined(__aarch64__)
    if (tn_current_isa() != TN_ISA_C)
        return vector_bf16(w, x, n);
#endif
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++)
        sum += tn_from_bf16(w[i]) * x[i];
    return sum;
}
