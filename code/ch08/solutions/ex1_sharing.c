/* Solution 8.1.
 *
 * A write to one total takes the whole cache line away from the other
 * cores. With 128 bytes for each total, no line holds two of them.
 *
 * The common wrong answer uses 64 bytes. That is right on x86 and wrong
 * on Apple's processors, whose lines have 128. Unused floats after the
 * total work as well as alignas, if the whole struct has 128 bytes: what
 * counts is the distance between two totals.
 */
#include "../team.h"

#include <math.h>
#include <stdalign.h>
#include <stdint.h>

enum { MOST_THREADS = 64 };

// ANCHOR: slot
/* The alignment also rounds the size of the struct up to 128 bytes. */
typedef struct {
    alignas(128) float total;
} slot;
// ANCHOR_END: slot

float sum_of_magnitudes(const float *x, size_t n, int threads,
                        uintptr_t *where);

float sum_of_magnitudes(const float *x, size_t n, int threads,
                        uintptr_t *where)
{
    slot slots[MOST_THREADS] = { { 0.0f } };
#pragma omp parallel num_threads(threads)
    {
        int t = omp_get_thread_num();
        where[t] = (uintptr_t)&slots[t].total;
#pragma omp for
        for (size_t i = 0; i < n; i++)
            slots[t].total += fabsf(x[i]);
    }
    float sum = 0.0f;
    for (int t = 0; t < threads; t++)
        sum += slots[t].total;
    return sum;
}
