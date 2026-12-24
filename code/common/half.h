/* 16-bit floats, for storage. The arithmetic stays in f32. */
#ifndef TN_HALF_H
#define TN_HALF_H

#include "isa.h"

/* One number. The conversion to 16 bits rounds to the nearest value,
   and between two of them to the one whose last bit is 0. */
uint16_t tn_to_f16(float x);
float tn_from_f16(uint16_t h);
uint16_t tn_to_bf16(float x);
float tn_from_bf16(uint16_t h);

/* Copy all elements of from to to. Both have the same shape, their rows
   are contiguous, and one of the two is f32. */
tn_status tn_convert(tn_tensor *to, const tn_tensor *from);

/* The sum of w[i] * x[i], where w has 16 bits. */
float tn_dot_f16(const uint16_t *w, const float *x, size_t n);
float tn_dot_bf16(const uint16_t *w, const float *x, size_t n);

#endif
