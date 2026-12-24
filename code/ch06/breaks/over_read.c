/* The last vector reads past the end of the arrays. */
#include <stdio.h>
#include <stdlib.h>

#include "../lanes.h"

// ANCHOR: over
/* "The buffer is large enough anyway." */
TARGET static float dot(const float *x, const float *y, size_t n)
{
    vec s = SET1(0.0f);
    for (size_t i = 0; i < n; i += LANES)
        s = FMA(s, LOAD(x + i), LOAD(y + i));
    return sum_all(s);
}
// ANCHOR_END: over

int main(void)
{
    enum { N = 13 };
    float *x = malloc(N * sizeof *x), *y = malloc(N * sizeof *y);
    if (x == NULL || y == NULL)
        return 1;
    for (int i = 0; i < N; i++)
        x[i] = y[i] = 1.0f;
    printf("%g\n", dot(x, y, N));
    free(x);
    free(y);
    return 0;
}
