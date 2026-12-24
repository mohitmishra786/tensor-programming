/* Products of n x n matrices with a different loop split among the
   threads, and what the same threads reach on registers. */
#include "../splits.h"
#include "../../ch03/peak.h"
#include "../../ch06/lanes.h"
#include "../team.h"
#include "bench.h"
#include "check.h"

enum { PACKED, COLUMNS, BLOCKS, SLIVERS, LIBRARY, PEAK, WAYS,
       STEPS = 1 << 17 };
static const char *const name[] = { "one thread", "loop 1", "loop 3",
                                    "loop 4", "library", "peak" };

int main(void)
{
    static const size_t ns[] = { 96, 192, 480, 960, 1920 };
    int most = omp_get_max_threads();
    need_threads(most);
    puts("n,threads,way,ns_per_multiply_add,q1,q3,min");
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
        for (int threads = 1; threads <= most; threads++) {
            tn_workspace work = { .threads = threads };
            double sample[WAYS][TN_RUNS];
            int ways = peak_lanes() > 0 ? WAYS : PEAK;
            for (int w = 0; w < ways; w++) {
                let_threads_sleep();
                for (int r = -1; r < TN_RUNS; r++) {
                    double start = tn_now(), amount = cube * repeat;
                    if (w == PEAK) {
#pragma omp parallel num_threads(threads)
                        {
                            float x = peak_many(STEPS, 1e-3f, 1e-3f);
                            tn_keep(&x);
                        }
                        amount = (double)STEPS * peak_accumulators()
                                 * LANES * threads;
                    }
                    for (int i = 0; w != PEAK && i < repeat; i++) {
                        if (w == PACKED)
                            MUST(tn_matmul_packed(&c, &a, &b, NULL));
                        else if (w == COLUMNS)
                            split_columns(&c, &a, &b, threads);
                        else if (w == BLOCKS)
                            split_blocks(&c, &a, &b, threads);
                        else if (w == SLIVERS)
                            split_slivers(&c, &a, &b, threads);
                        else
                            MUST(tn_matmul(&c, &a, &b, &work));
                    }
                    if (r >= 0)
                        sample[w][r] = (tn_now() - start) / amount;
                }
            }
            for (int w = 0; w < ways; w++) {
                tn_stats t = tn_summary(sample[w], TN_RUNS);
                printf("%zu,%d,%s,%.5f,%.5f,%.5f,%.5f\n", n, threads,
                       name[w], t.median, t.q1, t.q3, t.min);
            }
            fflush(stdout);
            tn_workspace_free(&work);
        }
        tn_free(&a);
        tn_free(&b);
        tn_free(&c);
    }
    return 0;
}
