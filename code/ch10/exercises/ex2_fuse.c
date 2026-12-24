/* Exercise 10.2. Fuse three loops.
 *
 * This function computes y[i] = exp(-x[i] * x[i]) * w[i]. It needs a
 * temporary array as long as x, and gives up when `spare` is less than
 * that. Change it so that it works for every n with only 64 spare
 * floats, and still uses tn_exp.
 *     make exercise CH=10 N=2
 * Then calculate how many bytes both versions move between memory and
 * the caches for a large n, and compare with the traffic that
 * make bench-ch10 counts for a similar function.
 */
#include "nn.h"

int gauss(const float *x, const float *w, float *y, size_t n, float *t,
          size_t spare);

int gauss(const float *x, const float *w, float *y, size_t n, float *t,
          size_t spare)
{
    if (spare < n)
        return 0;
    for (size_t i = 0; i < n; i++)
        t[i] = -x[i] * x[i];
    tn_exp(t, t, n);
    for (size_t i = 0; i < n; i++)
        y[i] = t[i] * w[i];
    return 1;
}
