/* The product of two pairs of int8 rows with smmla, an Arm instruction
   that multiplies a 2 x 8 matrix by an 8 x 2 matrix. */
#ifndef CH11_PAIRS_H
#define CH11_PAIRS_H

#include <stddef.h>
#include <stdint.h>

#if defined(__aarch64__)
#define HAVE_PAIRS 1
#include <arm_neon.h>

#define I8MM __attribute__((target("+i8mm")))

/* Store two rows of n elements in groups of eight: 8 of the first, 8 of
   the second. n is a multiple of 16. */
static inline void pack_pair(const int8_t *a0, const int8_t *a1,
                             int8_t *to, size_t n)
{
    for (size_t i = 0; i < n; i += 8) {
        vst1_s8(to + 2 * i, vld1_s8(a0 + i));
        vst1_s8(to + 2 * i + 8, vld1_s8(a1 + i));
    }
}

// ANCHOR: smmla
/* out[0..3] = a0.b0, a0.b1, a1.b0, a1.b1, from packed pairs. */
I8MM static inline void pair_product(const int8_t *a, const int8_t *b,
                                     size_t n, int32_t out[4])
{
    int32x4_t s[8];
    for (int u = 0; u < 8; u++)
        s[u] = vdupq_n_s32(0);
    size_t i = 0, bytes = 2 * n;
    for (; i + 128 <= bytes; i += 128)
        for (int u = 0; u < 8; u++)
            s[u] = vmmlaq_s32(s[u], vld1q_s8(a + i + 16 * u),
                              vld1q_s8(b + i + 16 * u));
    for (; i < bytes; i += 16)
        s[0] = vmmlaq_s32(s[0], vld1q_s8(a + i), vld1q_s8(b + i));
    for (int u = 1; u < 8; u++)
        s[0] = vaddq_s32(s[0], s[u]);
    vst1q_s32(out, s[0]);
}
// ANCHOR_END: smmla

/* The same from rows that are not packed. */
I8MM static inline void pair_unpacked(const int8_t *a0,
                                      const int8_t *a1,
                                      const int8_t *b0,
                                      const int8_t *b1, size_t n,
                                      int32_t out[4])
{
    int32x4_t s[8];
    for (int u = 0; u < 8; u++)
        s[u] = vdupq_n_s32(0);
    for (size_t i = 0; i < n; i += 16) {
        int64x2_t p = vreinterpretq_s64_s8(vld1q_s8(a0 + i));
        int64x2_t q = vreinterpretq_s64_s8(vld1q_s8(a1 + i));
        int64x2_t r = vreinterpretq_s64_s8(vld1q_s8(b0 + i));
        int64x2_t t = vreinterpretq_s64_s8(vld1q_s8(b1 + i));
        size_t u = i / 16 % 4 * 2;
        s[u] = vmmlaq_s32(s[u], vreinterpretq_s8_s64(vzip1q_s64(p, q)),
                          vreinterpretq_s8_s64(vzip1q_s64(r, t)));
        s[u + 1] = vmmlaq_s32(s[u + 1],
                              vreinterpretq_s8_s64(vzip2q_s64(p, q)),
                              vreinterpretq_s8_s64(vzip2q_s64(r, t)));
    }
    for (int u = 1; u < 8; u++)
        s[0] = vaddq_s32(s[0], s[u]);
    vst1q_s32(out, s[0]);
}
#else
#define HAVE_PAIRS 0
#endif

#endif
