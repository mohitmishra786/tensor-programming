/* Matrix products. Every function adds: C = C + A * B.
 *
 * C is m x n, A is m x k, B is k x n, all f32. C must not overlap A or
 * B.
 */
#ifndef TN_MATMUL_H
#define TN_MATMUL_H

#include "tensor.h"

/* The reference: loops i, j, k. Accepts any strides. */
tn_status tn_matmul_ref(tn_tensor *c, const tn_tensor *a,
                        const tn_tensor *b);

/* Loops i, k, j. Needs neighbours in a row to be adjacent in memory. */
tn_status tn_matmul_ikj(tn_tensor *c, const tn_tensor *a,
                        const tn_tensor *b);

/* Loops i, k, j on kc x nc blocks of B. Same stride rule. */
tn_status tn_matmul_blocked(tn_tensor *c, const tn_tensor *a,
                            const tn_tensor *b, size_t kc, size_t nc);

// ANCHOR: blocks
/* The size of the pieces that tn_matmul_packed works on. */
typedef struct {
    size_t mc; /* rows of A in one packed block */
    size_t kc; /* columns of A and rows of B in one packed block */
    size_t nc; /* columns of B in one packed block */
} tn_blocks;
// ANCHOR_END: blocks

/* Five loops around a small kernel, on packed copies of A and B.
   Same stride rule. blocks may be NULL for sizes chosen from the
   caches of this machine. Otherwise mc and nc must be multiples of the
   mr and nr of the kernel in use, see pack.h. */
tn_status tn_matmul_packed(tn_tensor *c, const tn_tensor *a,
                           const tn_tensor *b, const tn_blocks *blocks);

// ANCHOR: workspace
/* The threads and the packing buffers of a product. Start with
   tn_workspace work = { 0 }; and use it for one product after the
   other. The buffers grow when they have to. */
typedef struct {
    int threads;    /* 0 lets the library choose */
    tn_tensor a, b; /* a buffer per thread for A, a shared one for B */
} tn_workspace;

/* The product to use from now on. It packs, picks the fastest kernel
   and works with several threads. work may be NULL. The stride rule is
   the same. */
tn_status tn_matmul(tn_tensor *c, const tn_tensor *a,
                    const tn_tensor *b, tn_workspace *work);
void tn_workspace_free(tn_workspace *work);
// ANCHOR_END: workspace

/* y += x * transpose(w). Element (i, j) is the dot product of row i of
   x and row j of w. Nothing is packed, so this is the product for a few
   rows of x. Rows are contiguous. With threads = 0 the library
   chooses. */
tn_status tn_matmul_rows(tn_tensor *y, const tn_tensor *x,
                         const tn_tensor *w, int threads);

/* How many threads to use for so many multiply-adds. wanted is the
   number that the caller asks for, or 0. */
int tn_choose_threads(int wanted, double multiply_adds);

/* Shared by the functions above: do the shapes and types fit? With
   rows set, also require a stride of 1 inside each row. */
tn_status tn_matmul_check(const tn_tensor *c, const tn_tensor *a,
                          const tn_tensor *b, int rows);

#endif
