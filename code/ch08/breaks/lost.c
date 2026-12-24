/* Four threads add to one shared total, ten times. */
#include "../team.h"

#include <stdio.h>
#include <stdlib.h>

// ANCHOR: lost
static float add_racing(const float *x, size_t n)
{
    float sum = 0.0f;
#pragma omp parallel for num_threads(4)
    for (size_t i = 0; i < n; i++)
        sum += x[i]; /* a race: read, add, write */
    return sum;
}
// ANCHOR_END: lost

int main(void)
{
    enum { N = 1000000 };
    float *x = malloc(N * sizeof *x);
    if (x == NULL)
        return 1;
    for (size_t i = 0; i < N; i++)
        x[i] = 1.0f;
    printf("the sum of %d ones, five times\n", N);
    for (int run = 0; run < 5; run++)
        printf("%.0f\n", add_racing(x, N));
    free(x);
    return 0;
}
