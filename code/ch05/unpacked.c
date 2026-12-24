#include "unpacked.h"

// ANCHOR: kernel
/* tn_kernel_c, reading A and B where they are. */
void kernel_in_place(size_t k, const float *restrict a, ptrdiff_t rsa,
                     const float *restrict b, ptrdiff_t rsb,
                     float *restrict c, ptrdiff_t rsc)
{
    float sum[TN_MR][TN_NR] = { { 0.0f } };
    for (size_t p = 0; p < k; p++) {
        for (ptrdiff_t y = 0; y < TN_MR; y++)
            for (size_t x = 0; x < TN_NR; x++)
                sum[y][x] += a[y * rsa] * b[x];
        a += 1;   /* the next column of A */
        b += rsb; /* the next row of B */
    }
    for (ptrdiff_t y = 0; y < TN_MR; y++)
        for (ptrdiff_t x = 0; x < TN_NR; x++)
            c[y * rsc + x] += sum[y][x];
}
// ANCHOR_END: kernel

static size_t up_to(size_t block, size_t left)
{
    return block < left ? block : left;
}

tn_status matmul_unpacked(tn_tensor *c, const tn_tensor *a,
                          const tn_tensor *b, const tn_blocks *bs)
{
    tn_status s = tn_matmul_check(c, a, b, 1);
    if (s != TN_OK)
        return s;
    size_t m = c->shape[0], n = c->shape[1], k = a->shape[1];
    for (size_t j0 = 0; j0 < n; j0 += bs->nc)
        for (size_t p0 = 0; p0 < k; p0 += bs->kc)
            for (size_t i0 = 0; i0 < m; i0 += bs->mc) {
                size_t j1 = j0 + up_to(bs->nc, n - j0);
                size_t i1 = i0 + up_to(bs->mc, m - i0);
                size_t kk = up_to(bs->kc, k - p0);
                for (size_t j = j0; j < j1; j += TN_NR)
                    for (size_t i = i0; i < i1; i += TN_MR) {
                        if (i1 - i >= TN_MR && j1 - j >= TN_NR) {
                            kernel_in_place(
                                kk, tn_at(a, i, p0), a->stride[0],
                                tn_at(b, p0, j), b->stride[0],
                                tn_at(c, i, j), c->stride[0]);
                            continue;
                        }
                        for (size_t y = i; y < i1 && y < i + TN_MR; y++)
                            for (size_t p = p0; p < p0 + kk; p++)
                                for (size_t x = j;
                                     x < j1 && x < j + TN_NR; x++)
                                    *tn_at(c, y, x) += *tn_at(a, y, p)
                                                       * *tn_at(b, p, x);
                    }
            }
    return TN_OK;
}
