/* Exercise 2.3. Add n floats with a bound that hardly grows.
 *
 * Split the array in two halves, add up each half, and add the two
 * results. Each half is added in the same way. A term then passes
 * through about log2(n) additions, where the plain loop has n.
 *     make exercise CH=02 N=3
 * The version below is the plain loop. It is right, and not good enough.
 */
#include <stddef.h>

float sum_pairs(const float *x, size_t n);

float sum_pairs(const float *x, size_t n)
{
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++)
        sum += x[i];
    return sum;
}
