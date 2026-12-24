/* Where the threads spend their time during a product. The loops are
   those of tn_matmul with a clock around every step. `pieces` is the
   least number of tasks per thread. */
#include "../team.h"
#include "bench.h"
#include "check.h"
#include "pack.h"

enum { PACK_B, PACK_A, KERNEL, WAIT, GFLOPS, PARTS, MOST = 64 };
static const char *const name[] = { "copy B", "copy A", "kernel", "wait",
                                    "GFLOPS" };
static double spent[MOST][16]; /* one row, 128 bytes, per thread */

static size_t up_to(size_t block, size_t left)
{
    return block < left ? block : left;
}

static void lap(double *clock, int thread, int part_of_work)
{
    double now = tn_now();
    spent[thread][part_of_work] += now - *clock;
    *clock = now;
}

static void product(tn_tensor *c, const tn_tensor *a, const tn_tensor *b,
                    const tn_blocks *bs, size_t tasks, float *all,
                    float *pb, int threads)
{
    const tn_kernel *kernel = tn_current_kernel();
    size_t mr = kernel->mr, nr = kernel->nr, mc = bs->mc, kc = bs->kc;
    size_t m = c->shape[0], n = c->shape[1], k = a->shape[1];
    size_t tiles = (m + mr - 1) / mr;
#pragma omp parallel num_threads(threads)
    {
        int t = omp_get_thread_num();
        double clock = tn_now();
        float *pa = all + (size_t)t * mc * kc;
        for (size_t p0 = 0; p0 < k; p0 += kc) {
            size_t kk = up_to(kc, k - p0);
#pragma omp for schedule(static) nowait
            for (size_t j = 0; j < n; j += nr)
                tn_pack_b(pb + j * kk, tn_at(b, p0, j), b->stride[0], kk,
                          up_to(nr, n - j), nr);
            lap(&clock, t, PACK_B);
#pragma omp barrier
            lap(&clock, t, WAIT);
#pragma omp for schedule(dynamic) nowait
            for (size_t task = 0; task < tasks; task++) {
                size_t i = tiles * task / tasks * mr;
                size_t end = tiles * (task + 1) / tasks * mr;
                size_t mm = up_to(end, m) - i;
                tn_pack_a(pa, tn_at(a, i, p0), a->stride[0], mm, kk, mr);
                lap(&clock, t, PACK_A);
                tn_multiply_block(kernel, pa, pb, tn_at(c, i, 0),
                                  c->stride[0], mm, kk, n);
                lap(&clock, t, KERNEL);
            }
#pragma omp barrier
            lap(&clock, t, WAIT);
        }
    }
}

int main(void)
{
    static const size_t ns[] = { 192, 960 }; /* fewer than nc columns */
    int most = omp_get_max_threads();
    need_threads(most);
    if (most > MOST)
        return 1;
    puts("n,threads,pieces,rows,part,share_or_gflops,q1,q3,min");
    tn_caches caches = tn_cache_sizes();
    const tn_blocks start = tn_choose_blocks(&caches, tn_current_kernel());
    size_t mr = tn_current_kernel()->mr;
    for (int run = 0; run < 2 * 4 * most; run++) {
        size_t n = ns[run / 4 / most];
        int threads = run / 4 % most + 1;
        size_t tn = (size_t)threads, pieces = (size_t)1 << run % 4;
        tn_blocks bs = start;
        size_t rounds = (n + bs.mc * tn - 1) / (bs.mc * tn);
        size_t tiles = (n + mr - 1) / mr;
        size_t tasks = (rounds > pieces ? rounds : pieces) * tn;
        tasks = up_to(tasks, tiles);
        bs.mc = (tiles + tasks - 1) / tasks * mr;
        tn_tensor a, b, c, pa, pb;
        MUST(tn_create(&a, TN_F32, 2, (size_t[]){ n, n }));
        MUST(tn_create(&b, TN_F32, 2, (size_t[]){ n, n }));
        MUST(tn_create(&c, TN_F32, 2, (size_t[]){ n, n }));
        MUST(tn_create(&pa, TN_F32, 2,
                       (size_t[]){ tn, bs.mc * bs.kc }));
        MUST(tn_create(&pb, TN_F32, 2, (size_t[]){ n + 32, bs.kc }));
        MUST(tn_random(&a, 1));
        MUST(tn_random(&b, 2));
        MUST(tn_fill(&c, 0.0f));
        double sample[PARTS][TN_RUNS];
        let_threads_sleep();
        int repeat = n < 500 ? 20 : 1;
        for (int r = -1; r < TN_RUNS; r++) {
            memset(spent, 0, sizeof spent);
            double begin = tn_now();
            for (int i = 0; i < repeat; i++)
                product(&c, &a, &b, &bs, tasks, tn_f32(&pa),
                        tn_f32(&pb), threads);
            double all = (tn_now() - begin) * threads;
            double flop = 2.0 * (double)n * (double)n * (double)n;
            if (r >= 0)
                sample[GFLOPS][r] = flop * repeat * threads / all;
            for (int p = 0; r >= 0 && p < GFLOPS; p++) {
                double sum = 0.0;
                for (int t = 0; t < threads; t++)
                    sum += spent[t][p];
                sample[p][r] = sum / all;
            }
        }
        for (int p = 0; p < PARTS; p++) {
            tn_stats t = tn_summary(sample[p], TN_RUNS);
            printf("%zu,%d,%zu,%zu,%s,%.4f,%.4f,%.4f,%.4f\n", n,
                   threads, pieces, bs.mc, name[p], t.median, t.q1,
                   t.q3, t.min);
        }
        fflush(stdout);
        tn_free(&a);
        tn_free(&b);
        tn_free(&c);
        tn_free(&pa);
        tn_free(&pb);
    }
    return 0;
}
