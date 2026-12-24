#include "splits.h"

#include "check.h"
#include "team.h"

static size_t up_to(size_t block, size_t left)
{
    return block < left ? block : left;
}

static tn_tensor columns(const tn_tensor *t, size_t from, size_t to)
{
    tn_tensor v = *t;
    v.data = tn_at(t, 0, from);
    v.shape[1] = to - from;
    v.owner = 0;
    return v;
}

// ANCHOR: columns
void split_columns(tn_tensor *c, const tn_tensor *a, const tn_tensor *b,
                   int threads)
{
    size_t nr = tn_current_kernel()->nr;
    size_t n = c->shape[1], slivers = (n + nr - 1) / nr;
#pragma omp parallel num_threads(threads)
    {
        int t = omp_get_thread_num(), team = omp_get_num_threads();
        size_t from = up_to(part(slivers, t, team) * nr, n);
        size_t to = up_to(part(slivers, t + 1, team) * nr, n);
        if (from < to) {
            tn_tensor bt = columns(b, from, to);
            tn_tensor ct = columns(c, from, to);
            MUST(tn_matmul_packed(&ct, a, &bt, NULL));
        }
    }
}
// ANCHOR_END: columns

typedef struct {
    const tn_kernel *kernel;
    tn_blocks bs;
    tn_tensor pa, pb;
} setup;

static setup prepare(size_t copies_of_a)
{
    setup s = { .kernel = tn_current_kernel() };
    tn_caches caches = tn_cache_sizes();
    s.bs = tn_choose_blocks(&caches, s.kernel);
    size_t na = s.bs.mc * s.bs.kc * copies_of_a, nb = s.bs.nc * s.bs.kc;
    MUST(tn_create(&s.pa, TN_F32, 1, &na));
    MUST(tn_create(&s.pb, TN_F32, 1, &nb));
    return s;
}

void split_blocks(tn_tensor *c, const tn_tensor *a, const tn_tensor *b,
                  int threads)
{
    setup s = prepare((size_t)threads);
    size_t mc = s.bs.mc, kc = s.bs.kc, nc = s.bs.nc;
    size_t mr = s.kernel->mr, nr = s.kernel->nr;
    size_t m = c->shape[0], n = c->shape[1], k = a->shape[1];
    float *pa = tn_f32(&s.pa), *pb = tn_f32(&s.pb);
    // ANCHOR: blocks
    for (size_t j = 0; j < n; j += nc)
        for (size_t p = 0; p < k; p += kc) {
            size_t nn = up_to(nc, n - j), kk = up_to(kc, k - p);
            tn_pack_b(pb, tn_at(b, p, j), b->stride[0], kk, nn, nr);
#pragma omp parallel for num_threads(threads)
            for (size_t i = 0; i < m; i += mc) {
                size_t mm = up_to(mc, m - i);
                size_t t = (size_t)omp_get_thread_num();
                float *mine = pa + t * mc * kc;
                tn_pack_a(mine, tn_at(a, i, p), a->stride[0], mm, kk,
                          mr);
                tn_multiply_block(s.kernel, mine, pb, tn_at(c, i, j),
                                  c->stride[0], mm, kk, nn);
            }
        }
    // ANCHOR_END: blocks
    tn_free(&s.pa);
    tn_free(&s.pb);
}

void split_slivers(tn_tensor *c, const tn_tensor *a, const tn_tensor *b,
                   int threads)
{
    setup s = prepare(1);
    size_t mc = s.bs.mc, kc = s.bs.kc, nc = s.bs.nc;
    size_t mr = s.kernel->mr, nr = s.kernel->nr;
    size_t m = c->shape[0], n = c->shape[1], k = a->shape[1];
    float *pa = tn_f32(&s.pa), *pb = tn_f32(&s.pb);
    for (size_t j = 0; j < n; j += nc)
        for (size_t p = 0; p < k; p += kc) {
            size_t nn = up_to(nc, n - j), kk = up_to(kc, k - p);
            tn_pack_b(pb, tn_at(b, p, j), b->stride[0], kk, nn, nr);
            for (size_t i = 0; i < m; i += mc) {
                size_t mm = up_to(mc, m - i);
                tn_pack_a(pa, tn_at(a, i, p), a->stride[0], mm, kk, mr);
                // ANCHOR: slivers
#pragma omp parallel for num_threads(threads)
                for (size_t x = 0; x < nn; x += nr)
                    tn_multiply_block(s.kernel, pa, pb + x * kk,
                                      tn_at(c, i, j + x), c->stride[0],
                                      mm, kk, up_to(nr, nn - x));
                // ANCHOR_END: slivers
            }
        }
    tn_free(&s.pa);
    tn_free(&s.pb);
}
