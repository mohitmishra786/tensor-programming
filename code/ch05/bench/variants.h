/* The four products that chapter 5 compares, and the copying alone. */
#ifndef CH05_VARIANTS_H
#define CH05_VARIANTS_H

#include <string.h>

#include "check.h"
#include "../unpacked.h"

enum { IKJ, BLOCKED, UNPACKED, PACKED, COPIES, VARIANTS };
static const char *const variant_name[] = { "ikj", "blocked", "unpacked",
                                            "packed", "copies" };

/* Block sizes from the caches of this machine. */
static tn_blocks blocks;
static size_t block_side; /* the unpacked block of B is square */

static inline void choose_sizes(const tn_caches *caches)
{
    MUST(tn_use_isa(TN_ISA_C)); /* the 4 x 8 kernel in plain C */
    blocks = tn_choose_blocks(caches, tn_current_kernel());
    /* the largest multiple of 16 whose square fits in half of L1 */
    for (block_side = 16;
         (block_side + 16) * (block_side + 16) * sizeof(float)
             <= caches->l1 / 2;
         block_side += 16)
        ;
}

static inline size_t up_to(size_t block, size_t left)
{
    return block < left ? block : left;
}

/* Every copy that tn_matmul_packed makes, and no arithmetic. */
static inline void copies_only(const tn_tensor *a, const tn_tensor *b)
{
    size_t m = a->shape[0], k = a->shape[1], n = b->shape[1];
    size_t mc = up_to(blocks.mc, m + TN_MR), kc = up_to(blocks.kc, k);
    size_t nc = up_to(blocks.nc, n + TN_NR);
    tn_tensor pa, pb;
    MUST(tn_create(&pa, TN_F32, 1, (size_t[]){ mc * kc }));
    MUST(tn_create(&pb, TN_F32, 1, (size_t[]){ nc * kc }));
    for (size_t j = 0; j < n; j += blocks.nc)
        for (size_t p = 0; p < k; p += kc) {
            size_t kk = up_to(kc, k - p);
            tn_pack_b(tn_f32(&pb), tn_at(b, p, j), b->stride[0], kk,
                      up_to(blocks.nc, n - j), TN_NR);
            for (size_t i = 0; i < m; i += blocks.mc)
                tn_pack_a(tn_f32(&pa), tn_at(a, i, p), a->stride[0],
                          up_to(blocks.mc, m - i), kk, TN_MR);
        }
    tn_free(&pa);
    tn_free(&pb);
}

static inline void run_variant(int v, tn_tensor *c, const tn_tensor *a,
                               const tn_tensor *b)
{
    switch (v) {
    case IKJ:
        MUST(tn_matmul_ikj(c, a, b));
        break;
    case BLOCKED:
        MUST(tn_matmul_blocked(c, a, b, block_side, block_side));
        break;
    case UNPACKED:
        MUST(matmul_unpacked(c, a, b, &blocks));
        break;
    case PACKED:
        MUST(tn_matmul_packed(c, a, b, &blocks));
        break;
    case COPIES:
        copies_only(a, b);
        break;
    }
}

static inline tn_tensor matrix(size_t rows, size_t cols, uint64_t seed)
{
    tn_tensor t;
    MUST(tn_create(&t, TN_F32, 2, (size_t[]){ rows, cols }));
    MUST(tn_random(&t, seed));
    return t;
}

static inline tn_tensor square(size_t n, uint64_t seed)
{
    return matrix(n, n, seed);
}

#endif
