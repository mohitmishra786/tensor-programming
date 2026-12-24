#include "totals.h"

#include "team.h"

#include <math.h>
#include <stdint.h>

// ANCHOR: array
float add_in_array(const float *x, size_t n, float *total, size_t step,
                   int threads)
{
    /* all of them, because the team may be smaller than we ask for */
    for (int t = 0; t < threads; t++)
        total[(size_t)t * step] = 0.0f;
#pragma omp parallel num_threads(threads)
    {
        float *mine = total + (size_t)omp_get_thread_num() * step;
#pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++)
            *mine += x[i];
    }
    float sum = 0.0f;
    for (int t = 0; t < threads; t++)
        sum += total[(size_t)t * step];
    return sum;
}
// ANCHOR_END: array

float add_in_array_atomic(const float *x, size_t n, float *total,
                          size_t step, int threads)
{
    /* all of them, because the team may be smaller than we ask for */
    for (int t = 0; t < threads; t++)
        total[(size_t)t * step] = 0.0f;
#pragma omp parallel num_threads(threads)
    {
        float *mine = total + (size_t)omp_get_thread_num() * step;
#pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++)
#pragma omp atomic
            *mine += x[i];
    }
    float sum = 0.0f;
    for (int t = 0; t < threads; t++)
        sum += total[(size_t)t * step];
    return sum;
}

// ANCHOR: local
float add_in_local(const float *x, size_t n, int threads)
{
    float sum = 0.0f;
#pragma omp parallel num_threads(threads)
    {
        float mine = 0.0f;
#pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++)
            mine += x[i];
#pragma omp critical
        sum += mine;
    }
    return sum;
}
// ANCHOR_END: local

// ANCHOR: reduction
float add_reduction(const float *x, size_t n, int threads)
{
    float sum = 0.0f;
#pragma omp parallel for reduction(+ : sum) num_threads(threads)
    for (size_t i = 0; i < n; i++)
        sum += x[i];
    return sum;
}
// ANCHOR_END: reduction

// ANCHOR: atomic
float add_atomic(const float *x, size_t n, int threads)
{
    float sum = 0.0f;
#pragma omp parallel for num_threads(threads)
    for (size_t i = 0; i < n; i++)
#pragma omp atomic
        sum += x[i];
    return sum;
}
// ANCHOR_END: atomic

// ANCHOR: largest
static place better(place p, place q)
{
    if (q.value > p.value || (q.value == p.value && q.at < p.at))
        return q;
    return p;
}
#pragma omp declare reduction(better : place :                      \
                              omp_out = better(omp_out, omp_in))    \
    initializer(omp_priv = { -INFINITY, SIZE_MAX })

place largest(const float *x, size_t n, int threads)
{
    place best = { -INFINITY, SIZE_MAX };
#pragma omp parallel for reduction(better : best) num_threads(threads)
    for (size_t i = 0; i < n; i++)
        best = better(best, (place){ x[i], i });
    return best;
}
// ANCHOR_END: largest
