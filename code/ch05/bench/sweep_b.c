/* Time per multiply-add against the size of B, for the four products.
   A is 48 x n and B is n x n, so B can grow past every cache while the
   work stays small. */
#include "bench.h"
#include "variants.h"

enum { RUNS = 21, ROWS = 48 };

int main(void)
{
    static const size_t sizes[] = { 48,  80,   144,  272, 528,
                                    1040, 2064, 4112, 8208 };
    tn_caches caches = tn_cache_sizes();
    choose_sizes(&caches);
    printf("# blocked: %zu x %zu. packed: mc %zu, kc %zu, nc %zu\n",
           block_side, block_side, blocks.mc, blocks.kc, blocks.nc);
    printf("# ns per multiply-add, %d runs after one warm-up\n", RUNS);
    printf("variant,n,b_kib,median,q1,q3,min\n");
    for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
        size_t n = sizes[s];
        tn_tensor a = matrix(ROWS, n, 1), b = square(n, 2);
        tn_tensor c = matrix(ROWS, n, 3);
        double work = (double)ROWS * (double)n * (double)n;
        size_t repeat = (size_t)(5e6 / work) + 1;
        double sample[COPIES][RUNS];
        for (int r = -1; r < RUNS; r++)
            for (int v = 0; v < COPIES; v++) {
                double start = tn_now();
                for (size_t i = 0; i < repeat; i++)
                    run_variant(v, &c, &a, &b);
                if (r >= 0)
                    sample[v][r] = (tn_now() - start)
                                   / (work * (double)repeat);
            }
        for (int v = 0; v < COPIES; v++) {
            tn_stats x = tn_summary(sample[v], RUNS);
            printf("%s,%zu,%zu,%.4f,%.4f,%.4f,%.4f\n", variant_name[v],
                   n, n * n * 4 / 1024, x.median, x.q1, x.q3, x.min);
        }
        fflush(stdout);
        tn_free(&a);
        tn_free(&b);
        tn_free(&c);
    }
    return 0;
}
