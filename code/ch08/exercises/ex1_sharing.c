/* Exercise 8.1. A sum that gets slower with more threads.
 *
 * Every thread adds the absolute values of its part of x to its own
 * total, and the totals lie next to each other. The result is right.
 * Change where the totals are, so that no two threads write to the same
 * 128 bytes. That covers the 64-byte lines of x86 and most Arm
 * processors and the 128-byte lines of Apple's.
 *     make exercise CH=08 N=1
 * The test asks for the address that each thread writes to in the loop:
 * store the one of thread t in where[t].
 */
#include "../team.h"

#include <math.h>
#include <stdint.h>

enum { MOST_THREADS = 64 };

float sum_of_magnitudes(const float *x, size_t n, int threads,
                        uintptr_t *where);

float sum_of_magnitudes(const float *x, size_t n, int threads,
                        uintptr_t *where)
{
    float total[MOST_THREADS] = { 0.0f };
#pragma omp parallel num_threads(threads)
    {
        int t = omp_get_thread_num();
        where[t] = (uintptr_t)&total[t];
#pragma omp for
        for (size_t i = 0; i < n; i++)
            total[t] += fabsf(x[i]);
    }
    float sum = 0.0f;
    for (int t = 0; t < threads; t++)
        sum += total[t];
    return sum;
}
