/* Two other kernels with the tile of the library's kernel. */
#ifndef CH07_AUTO_H
#define CH07_AUTO_H

#include <stddef.h>

/* in C, for the compiler to vectorise */
void kernel_auto(size_t k, const float *a, const float *b, float *c,
                 ptrdiff_t rs);

/* with intrinsics, and the sums in an array */
void kernel_arrays(size_t k, const float *a, const float *b, float *c,
                   ptrdiff_t rs);

#endif
