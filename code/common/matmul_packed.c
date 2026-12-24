#include "pack.h"

#include <stdlib.h>

static size_t min_size(size_t a, size_t b)
{
    return a < b ? a : b;
}

static size_t round_up(size_t n, size_t step)
{
    return (n + step - 1) / step * step;
}

// ANCHOR: pack_b
void tn_pack_b(float *dst, const float *b, ptrdiff_t rs, size_t k,
               size_t n, size_t nr)
{
    for (size_t j = 0; j < n; j += nr) {
        size_t width = min_size(nr, n - j);
        for (size_t p = 0; p < k; p++) {
            const float *row = b + (ptrdiff_t)p * rs + j;
            for (size_t x = 0; x < width; x++)
                *dst++ = row[x];
            for (size_t x = width; x < nr; x++)
                *dst++ = 0.0f;
        }
    }
}
// ANCHOR_END: pack_b

// ANCHOR: pack_a
void tn_pack_a(float *dst, const float *a, ptrdiff_t rs, size_t m,
               size_t k, size_t mr)
{
    for (size_t i = 0; i < m; i += mr) {
        size_t height = min_size(mr, m - i);
        const float *first = a + (ptrdiff_t)i * rs;
        for (size_t p = 0; p < k; p++) {
            for (size_t y = 0; y < height; y++)
                *dst++ = first[(ptrdiff_t)y * rs + (ptrdiff_t)p];
            for (size_t y = height; y < mr; y++)
                *dst++ = 0.0f;
        }
    }
}
// ANCHOR_END: pack_a

// ANCHOR: kernel
void tn_kernel_c(size_t k, const float *restrict a,
                 const float *restrict b, float *restrict c,
                 ptrdiff_t rs)
{
    float sum[TN_MR][TN_NR] = { { 0.0f } };
    for (size_t p = 0; p < k; p++) {
        for (size_t y = 0; y < TN_MR; y++)
            for (size_t x = 0; x < TN_NR; x++)
                sum[y][x] += a[y] * b[x];
        a += TN_MR;
        b += TN_NR;
    }
    for (size_t y = 0; y < TN_MR; y++)
        for (size_t x = 0; x < TN_NR; x++)
            c[(ptrdiff_t)y * rs + (ptrdiff_t)x] += sum[y][x];
}
// ANCHOR_END: kernel

// ANCHOR: edge
void tn_kernel_edge(const tn_kernel *kernel, size_t k, const float *a,
                    const float *b, float *c, ptrdiff_t rs, size_t m,
                    size_t n)
{
    size_t nr = kernel->nr;
    float tile[TN_TILE_MAX] = { 0.0f };
    kernel->run(k, a, b, tile, (ptrdiff_t)nr);
    for (size_t y = 0; y < m; y++)
        for (size_t x = 0; x < n; x++)
            c[(ptrdiff_t)y * rs + (ptrdiff_t)x] += tile[y * nr + x];
}
// ANCHOR_END: edge

// ANCHOR: choose
tn_blocks tn_choose_blocks(const tn_caches *caches,
                           const tn_kernel *kernel)
{
    size_t f = sizeof(float), mr = kernel->mr, nr = kernel->nr;
    tn_blocks s;
    /* one sliver of B, kc x nr, takes half of L1 */
    s.kc = caches->l1 / 2 / (nr * f);
    if (s.kc > 512)
        s.kc = 512;
    /* the packed block of A, mc x kc, takes half of L2 */
    s.mc = caches->l2 / 2 / (s.kc * f) / mr * mr;
    /* the packed block of B, kc x nc, takes 4 MiB */
    s.nc = 4 * 1024 * 1024 / (s.kc * f) / nr * nr;
    return s;
}
// ANCHOR_END: choose

// ANCHOR: inner
/* Loops 4 and 5: one packed block of A times one packed block of B. */
void tn_multiply_block(const tn_kernel *kernel, const float *pa,
                       const float *pb, float *c, ptrdiff_t rs,
                       size_t m, size_t k, size_t n)
{
    size_t mr = kernel->mr, nr = kernel->nr;
    for (size_t j = 0; j < n; j += nr) {
        const float *b = pb + j * k;
        size_t w = min_size(nr, n - j);
        for (size_t i = 0; i < m; i += mr) {
            const float *a = pa + i * k;
            float *tile = c + (ptrdiff_t)i * rs + (ptrdiff_t)j;
            size_t h = min_size(mr, m - i);
            if (h == mr && w == nr)
                kernel->run(k, a, b, tile, rs);
            else
                tn_kernel_edge(kernel, k, a, b, tile, rs, h, w);
        }
    }
}
// ANCHOR_END: inner

void tn_packed_loops(const tn_kernel *kernel, tn_blocks bs, float *pa,
                     float *pb, tn_tensor *c, const tn_tensor *a,
                     const tn_tensor *b)
{
    size_t m = c->shape[0], n = c->shape[1], k = a->shape[1];
    size_t mr = kernel->mr, nr = kernel->nr;
    // ANCHOR: outer
    ptrdiff_t rsa = a->stride[0], rsb = b->stride[0];
    ptrdiff_t rsc = c->stride[0];
    for (size_t j0 = 0; j0 < n; j0 += bs.nc) {
        size_t nn = min_size(bs.nc, n - j0);
        for (size_t p0 = 0; p0 < k; p0 += bs.kc) {
            size_t kk = min_size(bs.kc, k - p0);
            tn_pack_b(pb, tn_at(b, p0, j0), rsb, kk, nn, nr);
            for (size_t i0 = 0; i0 < m; i0 += bs.mc) {
                size_t mm = min_size(bs.mc, m - i0);
                tn_pack_a(pa, tn_at(a, i0, p0), rsa, mm, kk, mr);
                tn_multiply_block(kernel, pa, pb, tn_at(c, i0, j0), rsc,
                                  mm, kk, nn);
            }
        }
    }
    // ANCHOR_END: outer
}

tn_status tn_matmul_packed(tn_tensor *c, const tn_tensor *a,
                           const tn_tensor *b, const tn_blocks *blocks)
{
    tn_status s = tn_matmul_check(c, a, b, 1);
    if (s != TN_OK)
        return s;
    const tn_kernel *kernel = tn_current_kernel();
    size_t mr = kernel->mr, nr = kernel->nr;
    tn_blocks bs;
    if (blocks != NULL) {
        bs = *blocks;
    } else {
        tn_caches caches = tn_cache_sizes();
        bs = tn_choose_blocks(&caches, kernel);
    }
    if (bs.kc == 0 || bs.mc == 0 || bs.nc == 0 || bs.mc % mr != 0
        || bs.nc % nr != 0)
        return TN_ERR_ARG;

    size_t m = c->shape[0], n = c->shape[1], k = a->shape[1];
    if (m == 0 || n == 0 || k == 0)
        return TN_OK;
    /* small products need less than one full block */
    bs.mc = min_size(bs.mc, round_up(m, mr));
    bs.kc = min_size(bs.kc, k);
    bs.nc = min_size(bs.nc, round_up(n, nr));

    size_t na, nb;
    if (!tn_mul_size(bs.mc, bs.kc, &na)
        || !tn_mul_size(bs.nc, bs.kc, &nb))
        return TN_ERR_OVERFLOW;
    tn_tensor pa = { 0 }, pb = { 0 };
    s = tn_create(&pa, TN_F32, 1, &na);
    if (s == TN_OK)
        s = tn_create(&pb, TN_F32, 1, &nb);
    if (s != TN_OK) {
        tn_free(&pa);
        return s;
    }

    tn_packed_loops(kernel, bs, tn_f32(&pa), tn_f32(&pb), c, a, b);
    tn_free(&pa);
    tn_free(&pb);
    return TN_OK;
}
