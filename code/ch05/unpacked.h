/* The five loops and the 4 x 8 kernel of tn_matmul_packed, without the
   copies. It exists to measure what packing adds, and nothing else
   uses it. Only full tiles go through the kernel.

   The code sits in a file of its own. When it was inlined into the
   benchmarks, GCC compiled it differently in each of them. */
#ifndef CH05_UNPACKED_H
#define CH05_UNPACKED_H

#include "pack.h"

/* tn_kernel_c, reading A and B where they are. */
void kernel_in_place(size_t k, const float *a, ptrdiff_t rsa,
                     const float *b, ptrdiff_t rsb, float *c,
                     ptrdiff_t rsc);

tn_status matmul_unpacked(tn_tensor *c, const tn_tensor *a,
                          const tn_tensor *b, const tn_blocks *bs);

#endif
