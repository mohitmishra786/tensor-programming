/* One thread, built without OpenMP like the programs of chapter 7. The
   packed product that allocates its buffers for every call, and the one
   that keeps them. `faults` is the number of times a product touched a
   page that the process did not have yet. */
#include "bench.h"
#include "check.h"
#include "matmul.h"

#include <stdio.h>
#include <sys/resource.h>

static double page_faults(void)
{
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
    return (double)u.ru_minflt;
}

int main(void)
{
    static const size_t ns[] = { 48,  64,  96,  128, 160, 192, 240,
                                 288, 384, 480, 576, 768, 960 };
    static const char *const name[] = { "allocated", "kept" };
    puts("n,way,ns_per_multiply_add,q1,q3,min,faults");
    for (size_t s = 0; s < sizeof ns / sizeof ns[0]; s++) {
        size_t n = ns[s];
        double cube = (double)n * (double)n * (double)n;
        int repeat = 1 + (int)(4e6 / cube);
        tn_tensor a, b, c;
        MUST(tn_create(&a, TN_F32, 2, (size_t[]){ n, n }));
        MUST(tn_create(&b, TN_F32, 2, (size_t[]){ n, n }));
        MUST(tn_create(&c, TN_F32, 2, (size_t[]){ n, n }));
        MUST(tn_random(&a, 1));
        MUST(tn_random(&b, 2));
        MUST(tn_fill(&c, 0.0f));
        for (int kept = 0; kept < 2; kept++) {
            tn_workspace work = { .threads = 1 };
            double sample[TN_RUNS], faults = 0.0;
            for (int r = -1; r < TN_RUNS; r++) {
                if (r == 0)
                    faults = page_faults();
                double start = tn_now();
                for (int i = 0; i < repeat; i++)
                    if (kept)
                        MUST(tn_matmul(&c, &a, &b, &work));
                    else
                        MUST(tn_matmul_packed(&c, &a, &b, NULL));
                if (r >= 0)
                    sample[r] = (tn_now() - start) / repeat / cube;
            }
            faults = (page_faults() - faults) / TN_RUNS / repeat;
            tn_workspace_free(&work);
            tn_stats t = tn_summary(sample, TN_RUNS);
            printf("%zu,%s,%.5f,%.5f,%.5f,%.5f,%.1f\n", n, name[kept],
                   t.median, t.q1, t.q3, t.min, faults);
        }
        fflush(stdout);
        tn_free(&a);
        tn_free(&b);
        tn_free(&c);
    }
    return 0;
}
