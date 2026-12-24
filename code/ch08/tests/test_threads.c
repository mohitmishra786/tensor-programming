/* tn_matmul with 1 to 7 threads must return the same bits as the packed
   product, for shapes around the sizes of the tiles and of the blocks.
   Also the ways to add from totals.c. */
#include "../splits.h"
#include "../team.h"
#include "../totals.h"
#include "check.h"

#include <string.h>

static tn_tensor matrix(size_t rows, size_t cols, uint64_t seed)
{
    tn_tensor t;
    MUST(tn_create(&t, TN_F32, 2, (size_t[]){ rows, cols }));
    MUST(tn_random(&t, seed));
    return t;
}

/* 0 if every way to compute C gives the same bits. */
static int differs(size_t m, size_t k, size_t n, tn_workspace *work)
{
    tn_tensor a = matrix(m, k, 1), b = matrix(k, n, 2);
    tn_tensor want = matrix(m, n, 3);
    MUST(tn_matmul_packed(&want, &a, &b, NULL));
    int bad = 0;
    for (int way = 0; way < 12; way++) {
        tn_tensor c = matrix(m, n, 3);
        if (way < 8) { /* 0 lets the library choose */
            work->threads = way;
            MUST(tn_matmul(&c, &a, &b, work));
        } else if (way == 8) {
            MUST(tn_matmul(&c, &a, &b, NULL));
        } else if (m * n * k > 0) {
            (way == 9    ? split_columns
             : way == 10 ? split_blocks
                         : split_slivers)(&c, &a, &b, 3);
        }
        bad |= m * n > 0
               && memcmp(tn_f32(&c), tn_f32(&want),
                         m * n * sizeof(float)) != 0;
        tn_free(&c);
    }
    tn_free(&a);
    tn_free(&b);
    tn_free(&want);
    return bad;
}

static int check_products(void)
{
    static const size_t sizes[] = { 0, 1, 5, 6, 7, 16, 17, 100, 131 };
    enum { S = sizeof sizes / sizeof sizes[0] };
    const tn_isa isa[2] = { TN_ISA_C, tn_best_isa() };
    int failures = 0, shapes = 0;
    tn_workspace work = { 0 }; /* one for all shapes and kernels */
    for (int v = 0; v < 2; v++) {
        MUST(tn_use_isa(isa[v]));
        for (size_t i = 0; i < S * S * S + 2; i++, shapes++) {
            size_t m = sizes[i % S], k = sizes[i / S % S];
            size_t n = sizes[i / S / S % S];
            if (i >= S * S * S) { /* more than one block */
                m = i % 2 ? 700 : 70;
                k = 530;
                n = i % 2 ? 40 : 300;
            }
            if (differs(m, k, n, &work) && failures++ < 5)
                printf("FAIL m=%zu k=%zu n=%zu\n", m, k, n);
        }
    }
    tn_tensor a = matrix(3, 3, 1), c = matrix(3, 3, 1);
    work.threads = -1;
    failures += tn_matmul(&c, &a, &a, &work) != TN_ERR_ARG;
    tn_workspace_free(&work);
    tn_free(&a);
    tn_free(&c);
    printf("%d shapes with up to 7 threads, %d failures\n", shapes,
           failures);
    return failures;
}

static int check_totals(void)
{
    enum { N = 1001, THREADS = 5 };
    float x[N], total[THREADS * 32];
    int failures = 0;
    for (int i = 0; i < N; i++)
        x[i] = (float)(i * 7 % 500); /* integers, so sums are exact */
    float want = 0.0f;
    for (int i = 0; i < N; i++)
        want += x[i];
    for (int t = 1; t <= THREADS; t++) {
        failures += add_in_array(x, N, total, 1, t) != want;
        failures += add_in_array(x, N, total, 32, t) != want;
        failures += add_in_array_atomic(x, N, total, 1, t) != want;
        failures += add_in_local(x, N, t) != want;
        failures += add_reduction(x, N, t) != want;
        failures += add_atomic(x, N, t) != want;
        place p = largest(x, N, t);
        failures += p.value != 499.0f || p.at != 357;
    }
    printf("sums and maximum with up to 5 threads, %d failures\n",
           failures);
    return failures;
}

int main(void)
{
    int failures = check_products();
    failures += check_totals();
    return failures != 0;
}
