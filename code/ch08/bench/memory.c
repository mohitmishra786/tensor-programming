/* Dot products by several threads, from arrays in the cache to arrays in
   memory. Every thread reads its own part, again and again. */
#include "../team.h"
#include "bench.h"
#include "check.h"
#include "vec.h"

int main(void)
{
    static const size_t kib[] = { 16, 128, 1024, 8192, 65536, 262144 };
    int most = omp_get_max_threads();
    need_threads(most);
    puts("kib,threads,gb_per_s,q1,q3,max");
    for (size_t s = 0; s < sizeof kib / sizeof kib[0]; s++) {
        size_t n = kib[s] * 1024 / 2 / sizeof(float); /* in x and in y */
        tn_tensor x, y;
        MUST(tn_create(&x, TN_F32, 2, (size_t[]){ 1, n }));
        MUST(tn_create(&y, TN_F32, 2, (size_t[]){ 1, n }));
        MUST(tn_fill(&x, 1.0f));
        MUST(tn_fill(&y, 1.0f));
        const float *px = tn_f32(&x), *py = tn_f32(&y);
        int repeat = 1 + (int)(65536 / kib[s]);
        for (int threads = 1; threads <= most; threads++) {
            double sample[TN_RUNS];
            let_threads_sleep();
            for (int r = -1; r < TN_RUNS; r++) {
                double start = tn_now();
#pragma omp parallel num_threads(threads)
                {
                    int t = omp_get_thread_num();
                    size_t from = part(n, t, threads);
                    size_t to = part(n, t + 1, threads);
                    for (int i = 0; i < repeat; i++) {
                        float d = tn_dot(px + from, py + from, to - from);
                        tn_keep(&d);
                    }
                }
                double bytes = (double)kib[s] * 1024 * repeat;
                if (r >= 0)
                    sample[r] = (tn_now() - start) / bytes;
            }
            tn_stats t = tn_summary(sample, TN_RUNS);
            printf("%zu,%d,%.3f,%.3f,%.3f,%.3f\n", kib[s], threads,
                   1 / t.median, 1 / t.q3, 1 / t.q1, 1 / t.min);
            fflush(stdout);
        }
        tn_free(&x);
        tn_free(&y);
    }
    return 0;
}
