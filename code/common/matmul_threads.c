#include "pack.h"

#ifdef _OPENMP
#include <omp.h>
#else
static int omp_get_max_threads(void)
{
    return 1;
}
static int omp_get_thread_num(void)
{
    return 0;
}
#endif

static size_t min_size(size_t a, size_t b)
{
    return a < b ? a : b;
}

static size_t round_up(size_t n, size_t step)
{
    return (n + step - 1) / step * step;
}

// ANCHOR: reserve
/* Keep the buffer if it is large enough. */
static tn_status reserve(tn_tensor *buffer, size_t n)
{
    if (buffer->data != NULL && buffer->shape[0] >= n)
        return TN_OK;
    tn_free(buffer);
    return tn_create(buffer, TN_F32, 1, &n);
}
// ANCHOR_END: reserve

void tn_workspace_free(tn_workspace *work)
{
    tn_free(&work->a);
    tn_free(&work->b);
}

// ANCHOR: threads
/* Less work than this per thread is not worth waking one up. */
enum { WORK_PER_THREAD = 250000 }; /* multiply-adds */

int tn_choose_threads(int wanted, double multiply_adds)
{
    if (wanted > 0)
        return wanted;
    int most = omp_get_max_threads();
    double useful = multiply_adds / WORK_PER_THREAD;
    return useful < 1 ? 1 : useful < most ? (int)useful : most;
}
// ANCHOR_END: threads

// ANCHOR: tasks
/* Into how many tasks to cut the rows of A. A task has at most mc rows
   and at least one tile. Every thread gets four or more, so that a fast
   core can take more of them than a slow one. */
static size_t count_tasks(size_t m, size_t mc, size_t mr, int threads)
{
    size_t t = (size_t)threads, tiles = (m + mr - 1) / mr;
    size_t rounds = (m + mc * t - 1) / (mc * t);
    return min_size((rounds > 4 ? rounds : 4) * t, tiles);
}
// ANCHOR_END: tasks

static tn_status product(tn_tensor *c, const tn_tensor *a,
                         const tn_tensor *b, tn_workspace *work)
{
    size_t m = c->shape[0], n = c->shape[1], k = a->shape[1];
    const tn_kernel *kernel = tn_current_kernel();
    size_t mr = kernel->mr, nr = kernel->nr;
    tn_caches caches = tn_cache_sizes();
    tn_blocks bs = tn_choose_blocks(&caches, kernel);
    int threads = tn_choose_threads(work->threads,
                                    (double)m * (double)n * (double)k);
    size_t tiles = (m + mr - 1) / mr;
    size_t tasks = count_tasks(m, bs.mc, mr, threads);
    /* the rows of the largest task */
    size_t rows = threads == 1 ? min_size(bs.mc, tiles * mr)
                               : (tiles + tasks - 1) / tasks * mr;
    size_t kc = min_size(bs.kc, k), nc = min_size(bs.nc, round_up(n, nr));

    /* All that can fail happens here, before there are threads. */
    size_t each = round_up(rows * kc, 32); /* whole cache lines */
    size_t all;
    if (!tn_mul_size(each, (size_t)threads, &all))
        return TN_ERR_OVERFLOW;
    tn_status s = reserve(&work->a, all);
    if (s == TN_OK)
        s = reserve(&work->b, kc * nc);
    if (s != TN_OK)
        return s;

    if (threads == 1) {
        bs = (tn_blocks){ rows, kc, nc };
        tn_packed_loops(kernel, bs, tn_f32(&work->a), tn_f32(&work->b), c,
                        a, b);
        return TN_OK;
    }

    // ANCHOR: parallel
#pragma omp parallel num_threads(threads)
    {
        size_t self = (size_t)omp_get_thread_num();
        float *pa = tn_f32(&work->a) + self * each;
        float *pb = tn_f32(&work->b);
        for (size_t j0 = 0; j0 < n; j0 += nc)
            for (size_t p0 = 0; p0 < k; p0 += kc) {
                size_t nn = min_size(nc, n - j0);
                size_t kk = min_size(kc, k - p0);
#pragma omp for schedule(static)
                for (size_t j = 0; j < nn; j += nr)
                    tn_pack_b(pb + j * kk, tn_at(b, p0, j0 + j),
                              b->stride[0], kk, min_size(nr, nn - j),
                              nr);
#pragma omp for schedule(dynamic)
                for (size_t t = 0; t < tasks; t++) {
                    size_t i = tiles * t / tasks * mr;
                    size_t end = tiles * (t + 1) / tasks * mr;
                    size_t mm = min_size(end, m) - i;
                    tn_pack_a(pa, tn_at(a, i, p0), a->stride[0], mm, kk,
                              mr);
                    tn_multiply_block(kernel, pa, pb, tn_at(c, i, j0),
                                      c->stride[0], mm, kk, nn);
                }
            }
    }
    // ANCHOR_END: parallel
    return TN_OK;
}

tn_status tn_matmul(tn_tensor *c, const tn_tensor *a,
                    const tn_tensor *b, tn_workspace *work)
{
    tn_status s = tn_matmul_check(c, a, b, 1);
    if (s != TN_OK)
        return s;
    if (work != NULL && work->threads < 0)
        return TN_ERR_ARG;
    if (c->shape[0] == 0 || c->shape[1] == 0 || a->shape[1] == 0)
        return TN_OK;
    tn_workspace own = { 0 };
    s = product(c, a, b, work != NULL ? work : &own);
    tn_workspace_free(&own);
    return s;
}
