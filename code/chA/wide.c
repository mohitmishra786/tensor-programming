#include "wide.h"

#include "cpu.h"
#include "pack.h"

static size_t min_size(size_t a, size_t b)
{
    return a < b ? a : b;
}

// ANCHOR: block
/* A packed block of A times a packed block of B. There is no edge tile:
   the kernel writes only the part that exists. */
static void multiply_block(const wide_kernel *kernel, const float *pa,
                           const float *pb, float *c, ptrdiff_t rs,
                           size_t m, size_t k, size_t n)
{
    for (size_t j = 0; j < n; j += kernel->nr)
        for (size_t i = 0; i < m; i += kernel->mr)
            kernel->run(k, pa + i * k, pb + j * k,
                        c + (ptrdiff_t)i * rs + (ptrdiff_t)j, rs,
                        min_size(kernel->mr, m - i),
                        min_size(kernel->nr, n - j));
}
// ANCHOR_END: block

tn_status wide_matmul(const wide_kernel *kernel, tn_tensor *c,
                      const tn_tensor *a, const tn_tensor *b)
{
    tn_status e = tn_matmul_check(c, a, b, 1);
    if (e != TN_OK)
        return e;
    size_t m = c->shape[0], n = c->shape[1], k = a->shape[1];
    size_t mr = kernel->mr, nr = kernel->nr;
    tn_caches caches = tn_cache_sizes();
    tn_blocks s = tn_choose_blocks(&caches,
                                   &(tn_kernel){ mr, nr, NULL });
    tn_tensor pa, pb;
    size_t size_a = s.mc * s.kc;
    size_t size_b = (min_size(s.nc, n) + nr) * min_size(s.kc, k);
    e = tn_create(&pa, TN_F32, 1, &size_a);
    if (e != TN_OK)
        return e;
    e = tn_create(&pb, TN_F32, 1, &size_b);
    if (e != TN_OK) {
        tn_free(&pa);
        return e;
    }
    for (size_t j = 0; j < n; j += s.nc)
        for (size_t p = 0; p < k; p += s.kc) {
            size_t w = min_size(s.nc, n - j), d = min_size(s.kc, k - p);
            tn_pack_b(tn_f32(&pb), tn_at(b, p, j), b->stride[0], d, w,
                      nr);
            for (size_t i = 0; i < m; i += s.mc) {
                size_t h = min_size(s.mc, m - i);
                tn_pack_a(tn_f32(&pa), tn_at(a, i, p), a->stride[0], h,
                          d, mr);
                multiply_block(kernel, tn_f32(&pa), tn_f32(&pb),
                               tn_at(c, i, j), c->stride[0], h, d, w);
            }
        }
    tn_free(&pa);
    tn_free(&pb);
    return TN_OK;
}

#if !defined(__x86_64__) && !defined(__linux__)
size_t wide_kernels(wide_kernel list[2]) { (void)list; return 0; }
size_t wide_lanes(void) { return 0; }
float wide_peak(size_t steps, float x, float y)
{
    (void)steps;
    return 0.0f * x * y;
}
float wide_dot_rest(const float *a, const float *b, size_t n)
{
    (void)a, (void)b, (void)n;
    return 0.0f;
}
float wide_dot_mask(const float *a, const float *b, size_t n)
{
    (void)a, (void)b, (void)n;
    return 0.0f;
}
#endif
