/* Time per multiply-add against n, for the four products.
   Usage: sweep_n [largest n] */
#include "bench.h"
#include "variants.h"

enum { RUNS = 21 };

int main(int argc, char **argv)
{
    static const size_t sizes[] = { 8, 16, 24, 32, 48, 64, 96, 144, 208,
                                    304, 400, 496, 608, 752, 1001, 1008,
                                    1024, 1040, 1200, 1504, 2000 };
    size_t limit = argc > 1 ? strtoul(argv[1], NULL, 10) : 2000;
    tn_caches caches = tn_cache_sizes();
    choose_sizes(&caches);
    printf("# blocked: %zu x %zu. packed: mc %zu, kc %zu, nc %zu\n",
           block_side, block_side, blocks.mc, blocks.kc, blocks.nc);
    printf("# ns per multiply-add, %d runs after one warm-up\n", RUNS);
    printf("variant,n,median,q1,q3,min\n");
    for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
        size_t n = sizes[s];
        if (n > limit)
            break;
        tn_tensor a = square(n, 1), b = square(n, 2), c = square(n, 3);
        double work = (double)n * (double)n * (double)n;
        /* repeat small products until one sample is about 1 ms */
        size_t repeat = (size_t)(5e6 / work) + 1;
        double sample[VARIANTS][RUNS];
        /* take turns, so that slow drift touches all of them alike */
        for (int r = -1; r < RUNS; r++)
            for (int v = 0; v < VARIANTS; v++) {
                double start = tn_now();
                for (size_t i = 0; i < repeat; i++)
                    run_variant(v, &c, &a, &b);
                double t = tn_now() - start;
                if (r >= 0)
                    sample[v][r] = t / (work * (double)repeat);
            }
        for (int v = 0; v < VARIANTS; v++) {
            tn_stats x = tn_summary(sample[v], RUNS);
            printf("%s,%zu,%.4f,%.4f,%.4f,%.4f\n", variant_name[v], n,
                   x.median, x.q1, x.q3, x.min);
        }
        fflush(stdout);
        tn_free(&a);
        tn_free(&b);
        tn_free(&c);
    }
    return 0;
}
