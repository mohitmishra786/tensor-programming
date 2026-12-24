#include "nn.h"

#include "vec.h"
#include "vexp.h"

#include <math.h>

void tn_exp_c(const float *x, float *y, size_t n)
{
    for (size_t i = 0; i < n; i++)
        y[i] = tn_vexp_c(x[i]);
}

// ANCHOR: loop
#if defined(__x86_64__)
TN_AVX2 void tn_exp_avx2(const float *x, float *y, size_t n)
{
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, tn_vexp_avx2(_mm256_loadu_ps(x + i)));
    if (i < n) { /* the tail goes through a full vector */
        float last[8] = { 0.0f };
        memcpy(last, x + i, (n - i) * sizeof *x);
        _mm256_storeu_ps(last, tn_vexp_avx2(_mm256_loadu_ps(last)));
        memcpy(y + i, last, (n - i) * sizeof *y);
    }
}
// ANCHOR_END: loop
#elif defined(__aarch64__)
void tn_exp_neon(const float *x, float *y, size_t n)
{
    size_t i = 0;
    for (; i + 4 <= n; i += 4)
        vst1q_f32(y + i, tn_vexp_neon(vld1q_f32(x + i)));
    if (i < n) {
        float last[4] = { 0.0f };
        memcpy(last, x + i, (n - i) * sizeof *x);
        vst1q_f32(last, tn_vexp_neon(vld1q_f32(last)));
        memcpy(y + i, last, (n - i) * sizeof *y);
    }
}
#endif

void tn_exp(const float *x, float *y, size_t n)
{
    switch (tn_current_isa()) {
#if defined(__x86_64__)
    case TN_ISA_AVX2:
        tn_exp_avx2(x, y, n);
        break;
#elif defined(__aarch64__)
    case TN_ISA_NEON:
        tn_exp_neon(x, y, n);
        break;
#endif
    default:
        tn_exp_c(x, y, n);
    }
}

// ANCHOR: lanes
enum { AT_ONCE = 8 };

/* The largest element, or -INFINITY. Eight running values let the
   compiler use vectors. */
static float largest_of(const float *x, size_t n)
{
    float best[AT_ONCE], all = -INFINITY;
    for (int l = 0; l < AT_ONCE; l++)
        best[l] = -INFINITY;
    size_t i = 0;
    for (; i + AT_ONCE <= n; i += AT_ONCE)
        for (int l = 0; l < AT_ONCE; l++)
            best[l] = x[i + l] > best[l] ? x[i + l] : best[l];
    for (; i < n; i++)
        best[0] = x[i] > best[0] ? x[i] : best[0];
    for (int l = 0; l < AT_ONCE; l++)
        all = best[l] > all ? best[l] : all;
    return all;
}

/* The sum in double precision, in the same way. */
static double sum_of(const float *x, size_t n)
{
    double sum[AT_ONCE] = { 0.0 }, all = 0.0;
    size_t i = 0;
    for (; i + AT_ONCE <= n; i += AT_ONCE)
        for (int l = 0; l < AT_ONCE; l++)
            sum[l] += (double)x[i + l];
    for (; i < n; i++)
        sum[0] += (double)x[i];
    for (int l = 0; l < AT_ONCE; l++)
        all += sum[l];
    return all;
}
// ANCHOR_END: lanes

// ANCHOR: softmax
void tn_softmax(float *x, size_t n)
{
    float largest = largest_of(x, n);
    for (size_t i = 0; i < n; i++)
        x[i] -= largest;
    tn_exp(x, x, n);
    float scale = (float)(1.0 / sum_of(x, n));
    for (size_t i = 0; i < n; i++)
        x[i] *= scale;
}
// ANCHOR_END: softmax

// ANCHOR: layer
void tn_layer_norm(const float *x, float *y, size_t n,
                   const float *gain, const float *bias, float eps)
{
    double squares = 0.0, mean = sum_of(x, n) / (double)n;
    for (size_t i = 0; i < n; i++) {
        double d = (double)x[i] - mean;
        squares += d * d;
    }
    double variance = squares / (double)n;
    float scale = (float)(1.0 / sqrt(variance + (double)eps));
    for (size_t i = 0; i < n; i++) {
        float z = (float)((double)x[i] - mean) * scale;
        y[i] = z * (gain ? gain[i] : 1.0f) + (bias ? bias[i] : 0.0f);
    }
}
// ANCHOR_END: layer

// ANCHOR: rms
void tn_rms_norm(const float *x, float *y, size_t n, const float *gain,
                 float eps)
{
    float mean = tn_dot(x, x, n) / (float)n;
    float scale = 1.0f / sqrtf(mean + eps);
    for (size_t i = 0; i < n; i++)
        y[i] = x[i] * scale * (gain ? gain[i] : 1.0f);
}
// ANCHOR_END: rms

// ANCHOR: silu
void tn_silu_times(float *h, const float *g, size_t n)
{
    enum { BLOCK = 256 }; /* floats that stay in the L1 cache */
    float t[BLOCK];
    for (size_t start = 0; start < n; start += BLOCK) {
        size_t count = n - start < BLOCK ? n - start : BLOCK;
        float *x = h + start;
        const float *y = g + start;
        for (size_t i = 0; i < count; i++)
            t[i] = -x[i];
        tn_exp(t, t, count);
        for (size_t i = 0; i < count; i++)
            x[i] = x[i] / (1.0f + t[i]) * y[i];
    }
}
// ANCHOR_END: silu
