/* The kernel for NEON. */
#include "pack.h"

#if defined(__aarch64__)
#include <arm_neon.h>

// ANCHOR: rows
/* Row y of the tile. Its element of A is in lane l of the vector v. */
#define ZERO(y)                                                      \
    float32x4_t s##y##0 = vdupq_n_f32(0.0f), s##y##1 = s##y##0,      \
                s##y##2 = s##y##0
#define ROW(y, v, l)                                                 \
    s##y##0 = vfmaq_laneq_f32(s##y##0, b0, v, l);                    \
    s##y##1 = vfmaq_laneq_f32(s##y##1, b1, v, l);                    \
    s##y##2 = vfmaq_laneq_f32(s##y##2, b2, v, l)
#define ADD(y)                                                       \
    vst1q_f32(c, vaddq_f32(vld1q_f32(c), s##y##0));                  \
    vst1q_f32(c + 4, vaddq_f32(vld1q_f32(c + 4), s##y##1));          \
    vst1q_f32(c + 8, vaddq_f32(vld1q_f32(c + 8), s##y##2));          \
    c += rs
// ANCHOR_END: rows

// ANCHOR: kernel
void tn_kernel_neon(size_t k, const float *a, const float *b, float *c,
                    ptrdiff_t rs)
{
    ZERO(0); ZERO(1); ZERO(2); ZERO(3);
    ZERO(4); ZERO(5); ZERO(6); ZERO(7);
    for (size_t p = 0; p < k; p++, a += 8, b += 12) {
        float32x4_t a0 = vld1q_f32(a), a1 = vld1q_f32(a + 4);
        float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4),
                    b2 = vld1q_f32(b + 8);
        ROW(0, a0, 0); ROW(1, a0, 1); ROW(2, a0, 2); ROW(3, a0, 3);
        ROW(4, a1, 0); ROW(5, a1, 1); ROW(6, a1, 2); ROW(7, a1, 3);
    }
    ADD(0); ADD(1); ADD(2); ADD(3); ADD(4); ADD(5); ADD(6); ADD(7);
}
// ANCHOR_END: kernel
#endif
