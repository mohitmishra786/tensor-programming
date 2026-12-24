/* Loops over arrays of floats. The arrays need no alignment. */
#ifndef TN_VEC_H
#define TN_VEC_H

#include "isa.h"

/* The sum of x[i] * y[i]. */
float tn_dot(const float *x, const float *y, size_t n);

/* y[i] += a * x[i]. x and y must not overlap. */
void tn_axpy(float a, const float *x, float *y, size_t n);

/* The versions behind the two functions above. */
float tn_dot_c(const float *x, const float *y, size_t n);
float tn_dot_avx2(const float *x, const float *y, size_t n);
float tn_dot_neon(const float *x, const float *y, size_t n);
void tn_axpy_c(float a, const float *x, float *y, size_t n);
void tn_axpy_avx2(float a, const float *x, float *y, size_t n);
void tn_axpy_neon(float a, const float *x, float *y, size_t n);

#endif
