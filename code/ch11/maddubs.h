/* A model of two x86 instructions in plain C, so that every machine can
   show what they do. The test compares it with the real ones. */
#ifndef CH11_MADDUBS_H
#define CH11_MADDUBS_H

#include <stdint.h>

// ANCHOR: maddubs
/* One 16-bit lane of _mm256_maddubs_epi16: two products, and a sum that
   stops at the limits of 16 bits. */
static inline int16_t maddubs(const uint8_t *a, const int8_t *b)
{
    int sum = a[0] * b[0] + a[1] * b[1];
    return (int16_t)(sum > 32767 ? 32767 : sum < -32768 ? -32768 : sum);
}
// ANCHOR_END: maddubs

/* One lane of _mm256_sign_epi8. */
static inline int8_t sign(int8_t b, int8_t a)
{
    return a > 0 ? b : a < 0 ? (int8_t)-b : 0;
}

#endif
