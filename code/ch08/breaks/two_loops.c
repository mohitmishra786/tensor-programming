/* The second loop reads what the first one wrote. An `omp for` ends with
   a barrier, so this is safe. `nowait` removes the barrier.
   Usage: two_loops barrier|nowait */
#include "../team.h"

#include <stdio.h>
#include <string.h>

enum { N = 4096 };
static float x[N];

// ANCHOR: barrier
static float with_barrier(void)
{
    float sum = 0.0f;
#pragma omp parallel num_threads(4)
    {
#pragma omp for
        for (int i = 0; i < N; i++)
            x[i] = 1.0f;
#pragma omp for reduction(+ : sum)
        for (int i = 0; i < N; i++)
            sum += x[N - 1 - i];
    }
    return sum;
}
// ANCHOR_END: barrier

static float without_barrier(void)
{
    float sum = 0.0f;
#pragma omp parallel num_threads(4)
    {
#pragma omp for nowait
        for (int i = 0; i < N; i++)
            x[i] = 1.0f;
#pragma omp for reduction(+ : sum)
        for (int i = 0; i < N; i++)
            sum += x[N - 1 - i];
    }
    return sum;
}

int main(int argc, char **argv)
{
    int safe = argc > 1 && strcmp(argv[1], "barrier") == 0;
    float sum = safe ? with_barrier() : without_barrier();
    printf("sum %.0f of %d\n", sum, N);
    return 0;
}
