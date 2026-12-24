/* Small products: buffers allocated for each one, buffers kept, and kept
   buffers with several threads. "automatic" lets the library choose.
   "1, not asleep" is one thread directly after a region with all. */
#include "../team.h"
#include "bench.h"
#include "check.h"
#include "matmul.h"

int main(void)
{
    static const size_t ns[] = { 16,  32,  48,  64,  80,  96,
                                 128, 160, 192, 288, 384, 576 };
    int most = omp_get_max_threads(), ways = most + 3;
    need_threads(most);
    if (most > 61)
        return 1;
    puts("n,way,us,q1,q3,min");
    for (size_t s = 0; s < sizeof ns / sizeof ns[0]; s++) {
        size_t n = ns[s];
        int repeat = 1 + (int)(4e6 / ((double)n * (double)n * (double)n));
        tn_tensor a, b, c;
        MUST(tn_create(&a, TN_F32, 2, (size_t[]){ n, n }));
        MUST(tn_create(&b, TN_F32, 2, (size_t[]){ n, n }));
        MUST(tn_create(&c, TN_F32, 2, (size_t[]){ n, n }));
        MUST(tn_random(&a, 1));
        MUST(tn_random(&b, 2));
        MUST(tn_fill(&c, 0.0f));
        static double sample[64][TN_RUNS];
        for (int w = 0; w < ways; w++) { /* w threads, 0 is automatic */
            int awake = w == most + 2;
            tn_workspace work = { .threads = awake ? 1 : w };
            let_threads_sleep();
            for (int r = -1; r < TN_RUNS; r++) {
                if (awake) {
#pragma omp parallel
                    tn_keep(&n);
                }
                double start = tn_now();
                for (int i = 0; i < repeat; i++)
                    if (w == most + 1)
                        MUST(tn_matmul_packed(&c, &a, &b, NULL));
                    else
                        MUST(tn_matmul(&c, &a, &b, &work));
                if (r >= 0)
                    sample[w][r] = (tn_now() - start) / repeat / 1000;
            }
            tn_workspace_free(&work);
            tn_stats t = tn_summary(sample[w], TN_RUNS);
            char name[32];
            snprintf(name, sizeof name, "%d", w);
            printf("%zu,\"%s\",%.3f,%.3f,%.3f,%.3f\n", n,
                   w == 0          ? "automatic"
                   : awake         ? "1, not asleep"
                   : w == most + 1 ? "allocated"
                                   : name,
                   t.median, t.q1, t.q3, t.min);
        }
        fflush(stdout);
        tn_free(&a);
        tn_free(&b);
        tn_free(&c);
    }
    return 0;
}
