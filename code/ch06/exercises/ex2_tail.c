/* Exercise 6.2. A tail without a loop.
 *
 * Return the dot product of n floats, where n is less than LANES. Use
 * one FMA on whole vectors. The arrays may end at the end of a page, so
 * no load may touch x[n].
 *     make exercise CH=06 N=2
 * AVX2 has _mm256_maskload_ps, which skips the lanes whose mask is zero.
 * NEON has nothing like it, so build a vector from a small array there.
 * Try it without looking at load_part in lanes.h. The starter gives up.
 */
#include "../lanes.h"

float dot_tail(const float *x, const float *y, size_t n);

TARGET float dot_tail(const float *x, const float *y, size_t n)
{
    (void)x, (void)y, (void)n;
    return sum_all(SET1(0.0f));
}
