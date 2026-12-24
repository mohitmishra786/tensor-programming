/* Solution 2.3.
 *
 * Each level of the recursion adds one addition to the path of a term.
 * There are ceil(log2(n)) levels, so the bound is gamma(20) for a
 * million terms, and gamma(1048575) for the plain loop.
 *
 * The common wrong answer stops the recursion at blocks of, say, 128 and
 * adds those in a loop. That is what a fast library does, because calls
 * cost time. Its path is 127 + log2(n / 128) additions, so it needs a
 * larger bound than the one in this test.
 */
#include <stddef.h>

float sum_pairs(const float *x, size_t n);

float sum_pairs(const float *x, size_t n)
{
    if (n == 0)
        return 0.0f;
    if (n == 1)
        return x[0];
    return sum_pairs(x, n / 2) + sum_pairs(x + n / 2, n - n / 2);
}
