/* Solution 6.1.
 *
 * The first element is a safe start value, zero is not. For the tail,
 * the last LANES elements are loaded once more. Some of them have been
 * seen already, and that does no harm: the maximum of a number with
 * itself is the number. The trick needs n >= LANES, so short arrays go
 * through a plain loop.
 *
 * A dot product cannot use this trick, because it would count some
 * products twice. The common wrong answer is a load that goes past the
 * end. It gives the right result until the array ends at the end of a
 * page.
 */
#include "../lanes.h"

float tn_max(const float *x, size_t n);

TARGET float tn_max(const float *x, size_t n)
{
    float largest = x[0];
    if (n < LANES) {
        for (size_t i = 1; i < n; i++)
            largest = x[i] > largest ? x[i] : largest;
        return largest;
    }
    vec best = LOAD(x + n - LANES);
    for (size_t i = 0; i + LANES <= n; i += LANES)
        best = MAX(best, LOAD(x + i));
    float lane[LANES];
    STORE(lane, best);
    for (int l = 0; l < LANES; l++)
        largest = lane[l] > largest ? lane[l] : largest;
    return largest;
}
