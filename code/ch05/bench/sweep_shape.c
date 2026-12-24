/* Time per multiply-add of the blocked loop for five shapes of the
   block of B. Every shape holds 16 KiB. */
#include "bench.h"
#include "variants.h"

enum { RUNS = 21 };

int main(void)
{
    static const size_t kcs[] = { 8, 16, 32, 64, 128 };
    enum { SHAPES = sizeof kcs / sizeof kcs[0] };
    static double sample[SHAPES][RUNS];
    printf("# ns per multiply-add, %d runs after one warm-up\n", RUNS);
    printf("n,kc,nc,median,q1,q3,min\n");
    for (size_t n = 1024; n <= 1040; n += 16) {
        tn_tensor a = square(n, 1), b = square(n, 2), c = square(n, 3);
        for (int r = -1; r < RUNS; r++)
            for (int i = 0; i < SHAPES; i++) {
                double start = tn_now();
                MUST(tn_matmul_blocked(&c, &a, &b, kcs[i],
                                       4096 / kcs[i]));
                if (r >= 0)
                    sample[i][r] = (tn_now() - start)
                                   / ((double)n * (double)n * (double)n);
            }
        for (int i = 0; i < SHAPES; i++) {
            tn_stats x = tn_summary(sample[i], RUNS);
            printf("%zu,%zu,%zu,%.4f,%.4f,%.4f,%.4f\n", n, kcs[i],
                   4096 / kcs[i], x.median, x.q1, x.q3, x.min);
        }
        tn_free(&a);
        tn_free(&b);
        tn_free(&c);
    }
    return 0;
}
