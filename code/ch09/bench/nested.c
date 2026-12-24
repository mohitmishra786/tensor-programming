/* Four products, and two libraries that both start threads. */
#include "../../ch08/team.h"
#include "../blas.h"
#include "bench.h"
#include "check.h"

enum { JOBS = 4 };

// ANCHOR: jobs
static void run_jobs(tn_tensor c[JOBS], const tn_tensor *a,
                     const tn_tensor *b, int threads)
{
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int j = 0; j < JOBS; j++)
        MUST(blas_matmul(&c[j], a, b));
}
// ANCHOR_END: jobs

static void compare(size_t n)
{
    static const struct {
        const char *name;
        int ours, blas;
    } way[] = {
        { "one thread", 1, 0 },
        { "threads in the library", 1, 1 },
        { "threads around the library", JOBS, 0 },
        { "both", JOBS, 1 },
    };
    tn_tensor a, b, c[JOBS];
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ n, n }));
    MUST(tn_create(&b, TN_F32, 2, (size_t[]){ n, n }));
    MUST(tn_random(&a, 1));
    MUST(tn_random(&b, 2));
    for (int j = 0; j < JOBS; j++) {
        MUST(tn_create(&c[j], TN_F32, 2, (size_t[]){ n, n }));
        MUST(tn_fill(&c[j], 0.0f));
    }
    for (size_t w = 0; w < sizeof way / sizeof way[0]; w++) {
        double sample[TN_RUNS];
        blas_use_threads(way[w].blas);
        let_threads_sleep();
        for (int r = -1; r < TN_RUNS; r++) {
            double start = tn_now();
            run_jobs(c, &a, &b, way[w].ours);
            if (r >= 0)
                sample[r] = (tn_now() - start) * 1e-3;
        }
        tn_stats t = tn_summary(sample, TN_RUNS);
        printf("%zu,\"%s\",%.1f,%.1f,%.1f,%.1f\n", n, way[w].name,
               t.median, t.q1, t.q3, t.min);
    }
    fflush(stdout);
    for (int j = 0; j < JOBS; j++)
        tn_free(&c[j]);
    tn_free(&a);
    tn_free(&b);
}

int main(void)
{
    printf("# blas: %s\n", blas_describe());
    puts("n,way,us,q1,q3,min");
    compare(48);
    compare(96);
    compare(256);
    compare(768);
    return 0;
}
