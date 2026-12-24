/* Our product and that of the BLAS library, with one thread and with
   all of them, for square matrices. Then for a vector times a matrix,
   the shape that a language model needs. */
#include "../../ch03/peak.h"
#include "../../ch06/lanes.h"
#include "../../ch08/team.h"
#include "../blas.h"
#include "bench.h"
#include "check.h"
#include "matmul.h"

enum { OURS, OURS_ALL, BLAS, BLAS_ALL, PEAK, LOOPS, GEMV, WAYS,
       STEPS = 1 << 17 };
static const char *const name[] = { "ours, 1", "ours, all", "blas, 1",
                                    "blas, all", "peak", "plain loops",
                                    "sgemv, 1" };

// ANCHOR: gemv
/* One row: the BLAS function for a matrix times a vector. c += a * B is
   the same as c += transpose(B) * a. */
static void row_times_matrix(tn_tensor *c, const tn_tensor *a,
                             const tn_tensor *b)
{
    cblas_sgemv(CblasRowMajor, CblasTrans, (int)b->shape[0],
                (int)b->shape[1], 1.0f, tn_f32(b), (int)b->stride[0],
                tn_f32(a), 1, 1.0f, tn_f32(c), 1);
}
// ANCHOR_END: gemv

static void product(int way, tn_tensor *c, const tn_tensor *a,
                    const tn_tensor *b, tn_workspace *space)
{
    if (way == OURS || way == OURS_ALL)
        MUST(tn_matmul(c, a, b, space));
    else if (way == LOOPS)
        MUST(tn_matmul_ikj(c, a, b));
    else if (way == GEMV)
        row_times_matrix(c, a, b);
    else
        MUST(blas_matmul(c, a, b));
}

static void compare(size_t m, size_t k, size_t n)
{
    double work = (double)m * (double)k * (double)n;
    int repeat = 1 + (int)(4e6 / work);
    tn_tensor a, b, c;
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ m, k }));
    MUST(tn_create(&b, TN_F32, 2, (size_t[]){ k, n }));
    MUST(tn_create(&c, TN_F32, 2, (size_t[]){ m, n }));
    MUST(tn_random(&a, 1));
    MUST(tn_random(&b, 2));
    MUST(tn_fill(&c, 0.0f));
    for (int w = 0; w < WAYS; w++) {
        /* two more ways for matrices with few rows */
        if ((w == LOOPS && m == n) || (w == GEMV && m != 1))
            continue;
        tn_workspace space = { .threads = w == OURS };
        double sample[TN_RUNS];
        blas_use_threads(w == BLAS_ALL);
        let_threads_sleep();
        for (int r = -1; r < TN_RUNS; r++) {
            double start = tn_now(), done = work * repeat;
            if (w == PEAK) {
                float x = peak_many(STEPS, 1e-3f, 1e-3f);
                tn_keep(&x);
                done = (double)STEPS * peak_accumulators() * LANES;
            }
            for (int i = 0; w != PEAK && i < repeat; i++)
                product(w, &c, &a, &b, &space);
            if (r >= 0)
                sample[r] = (tn_now() - start) / done;
        }
        tn_workspace_free(&space);
        tn_stats t = tn_summary(sample, TN_RUNS);
        printf("%zu,%zu,%zu,\"%s\",%.6f,%.6f,%.6f,%.6f\n", m, k, n,
               name[w], t.median, t.q1, t.q3, t.min);
    }
    fflush(stdout);
    tn_free(&a);
    tn_free(&b);
    tn_free(&c);
}

int main(void)
{
    static const size_t ns[] = { 4,   8,   16,  32,  48,  64,  96,  128,
                                 192, 288, 384, 576, 960, 1024, 1920 };
    printf("# blas: %s\n", blas_describe());
    puts("m,k,n,way,ns_per_multiply_add,q1,q3,min");
    for (size_t i = 0; i < sizeof ns / sizeof ns[0]; i++)
        compare(ns[i], ns[i], ns[i]);
    compare(1, 768, 768);
    compare(1, 2048, 2048);
    compare(8, 768, 768);
    return 0;
}
