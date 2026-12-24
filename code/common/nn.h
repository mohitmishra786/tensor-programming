/* The functions that a neural network needs besides matrix products.
   They work on one row of floats. x and y may be the same array. */
#ifndef TN_NN_H
#define TN_NN_H

#include "isa.h"

/* y[i] = exp(x[i]). Chapter 10 states the error. */
void tn_exp(const float *x, float *y, size_t n);

/* x[i] = exp(x[i]) / sum of all exp(x[j]). The results add up to 1. */
void tn_softmax(float *x, size_t n);

/* Subtract the mean and divide by the standard deviation. Then
   multiply by gain[i] and add bias[i]. gain and bias may be NULL. */
void tn_layer_norm(const float *x, float *y, size_t n,
                   const float *gain, const float *bias, float eps);

/* Divide by the root of the mean square. Then multiply by gain[i]. */
void tn_rms_norm(const float *x, float *y, size_t n, const float *gain,
                 float eps);

/* h[i] = silu(h[i]) * g[i], where silu(x) = x / (1 + exp(-x)). h and g
   must not overlap. */
void tn_silu_times(float *h, const float *g, size_t n);

/* The versions behind tn_exp. */
void tn_exp_c(const float *x, float *y, size_t n);
void tn_exp_avx2(const float *x, float *y, size_t n);
void tn_exp_neon(const float *x, float *y, size_t n);

#endif
