/* Time per multiply-add of the packed product against kc.
   The product is 480 x 8200 x 480, so that kc has room to grow. mc is
   adjusted so that the packed block of A keeps its size. */
#include "bench.h"
#include "variants.h"

enum { RUNS = 21, N = 480, K = 8200 };

int main(void)
{
    static const size_t kcs[] = { 8, 16, 32, 64, 128, 256, 512, 1024,
                                  2048, 4096, K };
    enum { KCS = sizeof kcs / sizeof kcs[0] };
    tn_caches caches = tn_cache_sizes();
    choose_sizes(&caches);
    size_t area = blocks.mc * blocks.kc;
    tn_tensor a = matrix(N, K, 1), b = matrix(K, N, 2);
    tn_tensor c = square(N, 3);
    static double sample[KCS][RUNS];
    tn_blocks bs[KCS];
    for (int i = 0; i < KCS; i++) {
        size_t mc = area / kcs[i] / TN_MR * TN_MR;
        bs[i] = (tn_blocks){ mc < TN_MR ? TN_MR : mc, kcs[i],
                             blocks.nc };
    }
    for (int r = -1; r < RUNS; r++)
        for (int i = 0; i < KCS; i++) {
            double start = tn_now();
            MUST(tn_matmul_packed(&c, &a, &b, &bs[i]));
            if (r >= 0)
                sample[i][r] = (tn_now() - start) / ((double)N * N * K);
        }
    printf("# %d x %d x %d, L1 %zu bytes, L2 %zu bytes\n", N, K, N,
           caches.l1, caches.l2);
    printf("# ns per multiply-add, %d runs after one warm-up\n", RUNS);
    printf("kc,mc,median,q1,q3,min\n");
    for (int i = 0; i < KCS; i++) {
        tn_stats x = tn_summary(sample[i], RUNS);
        printf("%zu,%zu,%.4f,%.4f,%.4f,%.4f\n", bs[i].kc, bs[i].mc,
               x.median, x.q1, x.q3, x.min);
    }
    tn_free(&a);
    tn_free(&b);
    tn_free(&c);
    return 0;
}
