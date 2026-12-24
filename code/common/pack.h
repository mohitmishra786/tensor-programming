/* Packing and the kernels behind tn_matmul_packed. */
#ifndef TN_PACK_H
#define TN_PACK_H

#include "cpu.h"
#include "isa.h"
#include "matmul.h"

// ANCHOR: kernel
/* A kernel adds the product of one sliver of A and one sliver of B to
   a tile of C with mr rows and nr columns. k is the length of the
   slivers, rs the distance between rows of c. */
typedef struct {
    size_t mr, nr;
    void (*run)(size_t k, const float *a, const float *b, float *c,
                ptrdiff_t rs);
} tn_kernel;

/* The kernel for tn_current_isa(). */
const tn_kernel *tn_current_kernel(void);
// ANCHOR_END: kernel

#define TN_MR 4       /* the tile of the plain C kernel */
#define TN_NR 8
#define TN_TILE_MAX 96 /* elements in the largest tile of any kernel */

void tn_kernel_c(size_t k, const float *a, const float *b, float *c,
                 ptrdiff_t rs); /* 4 x 8 */
#if defined(__x86_64__)
void tn_kernel_avx2(size_t k, const float *a, const float *b, float *c,
                    ptrdiff_t rs); /* 6 x 16 */
#elif defined(__aarch64__)
void tn_kernel_neon(size_t k, const float *a, const float *b, float *c,
                    ptrdiff_t rs); /* 8 x 12 */
#endif

/* Copy an m x k block of A into slivers of mr rows, column by column.
   rs is the distance between rows of a, in elements. */
void tn_pack_a(float *dst, const float *a, ptrdiff_t rs, size_t m,
               size_t k, size_t mr);

/* Copy a k x n block of B into slivers of nr columns, row by row. */
void tn_pack_b(float *dst, const float *b, ptrdiff_t rs, size_t k,
               size_t n, size_t nr);

/* Run a kernel for a tile of m x n, where m <= mr and n <= nr. */
void tn_kernel_edge(const tn_kernel *kernel, size_t k, const float *a,
                    const float *b, float *c, ptrdiff_t rs, size_t m,
                    size_t n);

/* Multiply a packed block of A, m x k, with a packed block of B, k x n,
   and add the product to c. */
void tn_multiply_block(const tn_kernel *kernel, const float *pa,
                       const float *pb, float *c, ptrdiff_t rs, size_t m,
                       size_t k, size_t n);

/* C = C + A * B by one thread. pa has room for mc x kc floats and pb for
   kc x nc. */
void tn_packed_loops(const tn_kernel *kernel, tn_blocks bs, float *pa,
                     float *pb, tn_tensor *c, const tn_tensor *a,
                     const tn_tensor *b);

/* Block sizes for a machine with these caches. */
tn_blocks tn_choose_blocks(const tn_caches *caches,
                           const tn_kernel *kernel);

#endif
