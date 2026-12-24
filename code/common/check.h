/* Checks shared by the tests. */
#ifndef TN_CHECK_H
#define TN_CHECK_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tensor.h"

/* Stop the test program when a call does not return TN_OK. */
static inline void tn_must(tn_status s, const char *file, int line)
{
    if (s != TN_OK) {
        printf("%s:%d: %s\n", file, line, tn_strerror(s));
        exit(1);
    }
}
#define MUST(call) tn_must((call), __FILE__, __LINE__)

/* gamma(n) = n u / (1 - n u). Higham, Accuracy and Stability of
   Numerical Algorithms, section 3.1. */
static inline double tn_gamma(double n, double u)
{
    return n * u / (1.0 - n * u);
}

/* Compare c with c0 + a * b, computed in double. Each element is a sum
   of k + 1 terms. In any order of summation a term passes through at
   most one multiplication and k additions, so the error is at most
   gamma(k + 1) times the sum of the absolute values. Returns the
   largest error as a fraction of its bound, or prints and returns 2. */
// ANCHOR: bound
static inline double tn_check_matmul(const tn_tensor *c,
                                     const tn_tensor *c0,
                                     const tn_tensor *a,
                                     const tn_tensor *b)
{
    double k = (double)a->shape[1], worst = 0.0;
    double g = tn_gamma(k + 1, 0x1p-24) + tn_gamma(k + 1, 0x1p-53);
    for (size_t i = 0; i < c->shape[0]; i++)
        for (size_t j = 0; j < c->shape[1]; j++) {
            double sum = *tn_at(c0, i, j), size = fabs(sum);
            for (size_t p = 0; p < a->shape[1]; p++) {
                double t = (double)*tn_at(a, i, p) * *tn_at(b, p, j);
                sum += t;
                size += fabs(t);
            }
            double bound = g * size + (k + 1) * 0x1p-149;
            double error = fabs(*tn_at(c, i, j) - sum);
            if (!(error <= bound)) { /* also true for NaN */
                printf("c[%zu][%zu] is %.9g, expected %.9g, "
                       "error %.3g, bound %.3g\n", i, j,
                       *tn_at(c, i, j), sum, error, bound);
                return 2.0;
            }
            worst = fmax(worst, error / bound);
        }
    return worst;
}
// ANCHOR_END: bound

#endif
