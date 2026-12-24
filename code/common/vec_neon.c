/* NEON versions of the loops in vec.h. */
#include "vec.h"

#if defined(__aarch64__)
#include <arm_neon.h>

// ANCHOR: dot
float tn_dot_neon(const float *x, const float *y, size_t n)
{
    enum { ACC = 8, LANES = 4 };
    float32x4_t s[ACC];
    for (int a = 0; a < ACC; a++)
        s[a] = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + ACC * LANES <= n; i += ACC * LANES)
        for (int a = 0; a < ACC; a++)
            s[a] = vfmaq_f32(s[a], vld1q_f32(x + i + a * LANES),
                             vld1q_f32(y + i + a * LANES));
    for (; i + LANES <= n; i += LANES)
        s[0] = vfmaq_f32(s[0], vld1q_f32(x + i), vld1q_f32(y + i));
    for (int half = ACC / 2; half > 0; half /= 2)
        for (int a = 0; a < half; a++)
            s[a] = vaddq_f32(s[a], s[a + half]);
    float sum = vaddvq_f32(s[0]);
    for (; i < n; i++)
        sum += x[i] * y[i];
    return sum;
}
// ANCHOR_END: dot

void tn_axpy_neon(float a, const float *x, float *y, size_t n)
{
    enum { AT_ONCE = 4, LANES = 4 };
    size_t i = 0;
    for (; i + AT_ONCE * LANES <= n; i += AT_ONCE * LANES) {
        float32x4_t v[AT_ONCE];
        for (int u = 0; u < AT_ONCE; u++)
            v[u] = vfmaq_n_f32(vld1q_f32(y + i + u * LANES),
                               vld1q_f32(x + i + u * LANES), a);
        for (int u = 0; u < AT_ONCE; u++)
            vst1q_f32(y + i + u * LANES, v[u]);
    }
    for (; i + LANES <= n; i += LANES)
        vst1q_f32(y + i, vfmaq_n_f32(vld1q_f32(y + i), vld1q_f32(x + i),
                                     a));
    for (; i < n; i++)
        y[i] += a * x[i];
}
#endif
