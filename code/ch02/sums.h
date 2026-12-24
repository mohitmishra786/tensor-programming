/* Three ways to compute the dot product of two float arrays. */
#ifndef CH02_SUMS_H
#define CH02_SUMS_H

#include <stddef.h>

// ANCHOR: chain
static inline float dot_chain(const float *x, const float *y, size_t n)
{
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++)
        sum += x[i] * y[i];
    return sum;
}
// ANCHOR_END: chain

// ANCHOR: eight
/* Eight sums side by side, added at the end. n is a multiple of 8. */
static inline float dot_eight(const float *x, const float *y, size_t n)
{
    float s[8] = { 0 };
    for (size_t i = 0; i < n; i += 8)
        for (size_t l = 0; l < 8; l++)
            s[l] += x[i + l] * y[i + l];
    return ((s[0] + s[1]) + (s[2] + s[3]))
           + ((s[4] + s[5]) + (s[6] + s[7]));
}
// ANCHOR_END: eight

// ANCHOR: kahan
/* Kahan summation. lost holds what the last addition rounded away. */
static inline float dot_kahan(const float *x, const float *y, size_t n)
{
    float sum = 0.0f, lost = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float term = x[i] * y[i] - lost;
        float next = sum + term;
        lost = (next - sum) - term;
        sum = next;
    }
    return sum;
}
// ANCHOR_END: kahan

#endif
