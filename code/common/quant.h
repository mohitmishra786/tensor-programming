/* int8 matrices, with a scale for each row. */
#ifndef TN_QUANT_H
#define TN_QUANT_H

#include "isa.h"

// ANCHOR: type
/* Element (i, j) stands for the number data[i][j] * scale[i]. */
typedef struct {
    tn_tensor data;  /* int8, rows x cols, values from -127 to 127 */
    tn_tensor scale; /* f32, rows x 1 */
} tn_q8;
// ANCHOR_END: type

/* Convert n finite floats to int8 and return the scale. The error of
   each is at most half the scale. If all are tiny, below 1e-36, the
   result is 0 with a scale of 0. */
float tn_q8_row(const float *x, int8_t *q, size_t n);

/* Convert a matrix, one row after the other. */
tn_status tn_q8_create(tn_q8 *q, const tn_tensor *w);
void tn_q8_free(tn_q8 *q);

/* y[i][j] += the dot product of row i of x and row j of w. So this adds
   x * transpose(w) to y. The rows of x are converted to int8 first.
   threads = 0 lets the library choose. */
tn_status tn_q8_matmul(tn_tensor *y, const tn_tensor *x, const tn_q8 *w,
                       int threads);

/* The sum of a[i] * b[i], for values from -127 to 127 and n up to
   TN_DOT_I8_MAX. */
#define TN_DOT_I8_MAX 133144 /* 2^31 / 127^2 */
typedef int32_t tn_dot_i8_fn(const int8_t *a, const int8_t *b,
                             size_t n);
tn_dot_i8_fn tn_dot_i8;

/* The function behind tn_dot_i8, for loops that call it often. */
tn_dot_i8_fn *tn_current_dot_i8(void);

/* The versions that this processor can run, from the slowest to the
   fastest. */
typedef struct {
    const char *name;
    tn_dot_i8_fn *dot;
} tn_dot_i8_way;
size_t tn_dot_i8_ways(tn_dot_i8_way way[4]);

#endif
