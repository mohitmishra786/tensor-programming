/* Numbers with a fixed point: integers that count a small unit. */
#ifndef CHB_FIXED_H
#define CHB_FIXED_H

#include <stddef.h>
#include <stdint.h>

// ANCHOR: q16
/* Q16.16: the number is q / 65536 */
typedef int32_t q16;

/* The nearest number that the type has */
static inline int32_t sat32(int64_t x)
{
    return x > INT32_MAX ? INT32_MAX
         : x < INT32_MIN ? INT32_MIN : (int32_t)x;
}

/* x / 2^shift, rounded to the nearest integer. shift is 1 to 62.
   >> of a negative number rounds down on every compiler we use. */
static inline int64_t shift_round(int64_t x, int shift)
{
    return (x + ((int64_t)1 << (shift - 1))) >> shift;
}

static inline q16 q16_mul(q16 a, q16 b)
{
    return sat32(shift_round((int64_t)a * b, 16));
}
// ANCHOR_END: q16

// ANCHOR: dot
/* Products of numbers below 128 have at most 46 bits, so 2^17 of them
   fit into the sum. */
static inline q16 q16_dot(const q16 *a, const q16 *b, size_t n)
{
    int64_t sum = 0;
    for (size_t i = 0; i < n; i++)
        sum += (int64_t)a[i] * b[i];
    return sat32(shift_round(sum, 16));
}
// ANCHOR_END: dot

static inline int16_t sat16(int32_t x)
{
    return x > INT16_MAX ? INT16_MAX
         : x < INT16_MIN ? INT16_MIN : (int16_t)x;
}

// ANCHOR: factor
/* A factor above 0 as m / 2^shift, with m from 2^30 to 2^31 - 1 */
typedef struct {
    int32_t m;
    int shift;
} factor;

static inline int32_t times(int32_t x, factor f)
{
    return sat32(shift_round((int64_t)x * f.m, f.shift));
}
// ANCHOR_END: factor

#endif
