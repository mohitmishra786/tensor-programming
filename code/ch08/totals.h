/* Ways to add n floats with several threads. */
#ifndef CH08_TOTALS_H
#define CH08_TOTALS_H

#include <stddef.h>

/* Each thread adds to its own total. The totals are `step` floats apart,
   and total has room for step * threads of them. */
float add_in_array(const float *x, size_t n, float *total, size_t step,
                   int threads);
/* The same, but every addition is atomic. */
float add_in_array_atomic(const float *x, size_t n, float *total,
                          size_t step, int threads);
float add_in_local(const float *x, size_t n, int threads);
float add_reduction(const float *x, size_t n, int threads);
float add_atomic(const float *x, size_t n, int threads);

typedef struct {
    float value;
    size_t at;
} place;
/* The largest element, and the first index where it is. */
place largest(const float *x, size_t n, int threads);

#endif
