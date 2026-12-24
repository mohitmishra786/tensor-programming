/* Exercise 10.1. Break the naive softmax.
 *
 * It computes exp(x[i]) and divides by the sum. Fill x with n finite
 * numbers, none larger than 200 in absolute value, so that the result
 * is wrong.
 *     too_large   at least one result is NaN
 *     too_small   every result is NaN
 *     lost        no NaN, and still the largest result is
 *                 off by more than 1% because some terms are gone
 *     make exercise CH=10 N=1
 * The starter gives an input that is harmless.
 */
#include <stddef.h>

void too_large(float *x, size_t n);
void too_small(float *x, size_t n);
void lost(float *x, size_t n);

static void harmless(float *x, size_t n)
{
    for (size_t i = 0; i < n; i++)
        x[i] = (float)(i % 3);
}

void too_large(float *x, size_t n)
{
    harmless(x, n);
}

void too_small(float *x, size_t n)
{
    harmless(x, n);
}

void lost(float *x, size_t n)
{
    harmless(x, n);
}
