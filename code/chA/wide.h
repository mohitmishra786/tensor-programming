/* Kernels for vectors that are wider than those of the library, or
   whose width is only known when the program runs. */
#ifndef CHA_WIDE_H
#define CHA_WIDE_H

#include "matmul.h"

// ANCHOR: kernel
/* Like tn_kernel, but it also gets the size of the part of the tile
   that exists: m rows and n columns. */
typedef struct {
    char name[24];
    size_t mr, nr;
    void (*run)(size_t k, const float *a, const float *b, float *c,
                ptrdiff_t rs, size_t m, size_t n);
} wide_kernel;
// ANCHOR_END: kernel

/* The kernels that this machine can run. Returns how many, 0 to 2. */
size_t wide_kernels(wide_kernel list[2]);

/* C = C + A * B with one thread and one of these kernels. The stride
   rule is that of tn_matmul. */
tn_status wide_matmul(const wide_kernel *kernel, tn_tensor *c,
                      const tn_tensor *a, const tn_tensor *b);

/* Dot products with the widest vectors. The first one finishes with
   single floats, and the second one with a mask. They return 0 without
   AVX-512 or SVE. */
float wide_dot_rest(const float *a, const float *b, size_t n);
float wide_dot_mask(const float *a, const float *b, size_t n);

/* Lanes, and multiply-adds on 12 registers, each `steps` times */
size_t wide_lanes(void);
float wide_peak(size_t steps, float x, float y);

#endif
