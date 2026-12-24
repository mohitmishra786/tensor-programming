/* Exercise 6.1. The largest element.
 *
 * Return the largest of x[0] to x[n - 1]. n is at least 1, and there is
 * no NaN in x. Use the names from lanes.h, and your function works with
 * AVX2 and with NEON.
 *     make exercise CH=06 N=1
 * The starter has two bugs. One shows when all elements are negative,
 * the other when n is not a multiple of LANES.
 */
#include "../lanes.h"

float tn_max(const float *x, size_t n);

TARGET float tn_max(const float *x, size_t n)
{
    vec best = SET1(0.0f);
    for (size_t i = 0; i + LANES <= n; i += LANES)
        best = MAX(best, LOAD(x + i));
    float lane[LANES], largest = 0.0f;
    STORE(lane, best);
    for (int l = 0; l < LANES; l++)
        largest = lane[l] > largest ? lane[l] : largest;
    return largest;
}
