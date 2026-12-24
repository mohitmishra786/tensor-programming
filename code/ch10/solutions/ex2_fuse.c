/* Solution 10.2.
 *
 * The three steps run on 64 floats, then on the next 64. The temporary
 * array stays in the L1 cache and never reaches the memory.
 *
 * For large n the first version reads x, w and t and writes t and y.
 * Every line of t is fetched, written back, and fetched again if n is
 * larger than the caches. With blocks only x, w and y remain.
 *
 * The common wrong answer calls tn_exp for one float at a time. The
 * traffic is the same, but each call uses one lane and wastes the
 * others.
 */
#include "nn.h"

int gauss(const float *x, const float *w, float *y, size_t n, float *t,
          size_t spare);

// ANCHOR: fused
int gauss(const float *x, const float *w, float *y, size_t n, float *t,
          size_t spare)
{
    size_t block = spare < 64 ? spare : 64;
    if (block == 0)
        return n == 0;
    for (size_t start = 0; start < n; start += block) {
        size_t count = n - start < block ? n - start : block;
        for (size_t i = 0; i < count; i++)
            t[i] = -x[start + i] * x[start + i];
        tn_exp(t, t, count);
        for (size_t i = 0; i < count; i++)
            y[start + i] = t[i] * w[start + i];
    }
    return 1;
}
// ANCHOR_END: fused
