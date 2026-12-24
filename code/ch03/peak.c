#include "peak.h"

#if defined(__x86_64__)
#include <immintrin.h>
#define TARGET __attribute__((target("avx2,fma")))
typedef __m256 vec;
enum { LANES = 8, MANY = 12 };
#define SET1(x) _mm256_set1_ps(x)
#define FMA(s, x, y) _mm256_fmadd_ps(x, y, s) /* s + x * y */
#define STORE(p, v) _mm256_storeu_ps(p, v)

int peak_lanes(void)
{
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")
               ? LANES
               : 0;
}
#elif defined(__aarch64__)
#include <arm_neon.h>
#define TARGET
typedef float32x4_t vec;
enum { LANES = 4, MANY = 24 };
#define SET1(x) vdupq_n_f32(x)
#define FMA(s, x, y) vfmaq_f32(s, x, y) /* s + x * y */
#define STORE(p, v) vst1q_f32(p, v)

int peak_lanes(void)
{
    return LANES;
}
#endif

int peak_accumulators(void)
{
    return MANY;
}

// ANCHOR: many
TARGET float peak_many(size_t steps, float x, float y)
{
    vec s[MANY], vx = SET1(x), vy = SET1(y);
    for (int a = 0; a < MANY; a++)
        s[a] = SET1((float)a);
    for (size_t i = 0; i < steps; i++)
        for (int a = 0; a < MANY; a++)
            s[a] = FMA(s[a], vx, vy); /* s + x * y */
    float lane[LANES], sum = 0.0f;
    for (int a = 0; a < MANY; a++) {
        STORE(lane, s[a]);
        sum += lane[0];
    }
    return sum;
}
// ANCHOR_END: many

TARGET float peak_one(size_t steps, float x, float y)
{
    vec s = SET1(1.0f), vx = SET1(x), vy = SET1(y);
    for (size_t i = 0; i < steps; i++)
        s = FMA(s, vx, vy);
    float lane[LANES];
    STORE(lane, s);
    return lane[0];
}

// ANCHOR: chain
#if defined(__x86_64__)
#define ADD "add %1, %0\n\t"
#else
#define ADD "add %0, %0, %1\n\t"
#endif
#define ADD4 ADD ADD ADD ADD

unsigned long add_chain(size_t count)
{
    unsigned long x = 0, one = 1;
    for (size_t i = 0; i < count; i += 16)
        __asm__ volatile(ADD4 ADD4 ADD4 ADD4 : "+r"(x) : "r"(one));
    return x;
}
// ANCHOR_END: chain
