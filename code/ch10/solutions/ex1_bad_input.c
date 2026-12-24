/* Solution 10.1.
 *
 * The largest float is about exp(88.72). One x of 89 makes its term
 * infinite and the sum too. Infinity divided by infinity is NaN. The
 * finite terms are divided by infinity and give 0.
 *
 * The smallest float above zero is 2^-149, about exp(-103.3). Half of
 * it, exp(-103.97), is where the result becomes 0. If all x are
 * smaller, the sum is 0 as well, and 0 / 0 is NaN.
 *
 * For the third input all terms are close to the edge. exp(-103) is a
 * float with a single significant bit, so it is off by many percent.
 * The terms at -104 are 0, although the largest one is only e times as big,
 * and together they matter. The common wrong answer mixes large and
 * small numbers, such as 80 and -104. The small terms are lost there
 * too, but they are so small that nobody would notice.
 */
#include <stddef.h>

void too_large(float *x, size_t n);
void too_small(float *x, size_t n);
void lost(float *x, size_t n);

static void fill(float *x, size_t n, float value)
{
    for (size_t i = 0; i < n; i++)
        x[i] = value;
}

// ANCHOR: inputs
void too_large(float *x, size_t n)
{
    fill(x, n, 0.0f);
    x[0] = 89.0f;
}

void too_small(float *x, size_t n)
{
    fill(x, n, -110.0f);
}

void lost(float *x, size_t n)
{
    fill(x, n, -104.0f);
    x[0] = -103.0f;
}
// ANCHOR_END: inputs
