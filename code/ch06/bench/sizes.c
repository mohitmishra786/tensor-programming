/* Plain C against the library, for vectors from 4 KiB to 64 MiB. */
#include <stdio.h>

#include "bench.h"
#include "check.h"
#include "vec.h"

int main(void)
{
    puts("bytes,way,ns_per_element,q1,q3,min");
    for (size_t bytes = 4096; bytes <= 64u << 20; bytes *= 2) {
        size_t n = bytes / 8; /* two vectors of floats */
        size_t repeat = (2u << 20) / n + 1;
        tn_tensor x, y;
        MUST(tn_create(&x, TN_F32, 2, (size_t[]){ 1, n }));
        MUST(tn_create(&y, TN_F32, 2, (size_t[]){ 1, n }));
        MUST(tn_random(&x, 1));
        MUST(tn_random(&y, 2));
        double sample[2][TN_RUNS];
        for (int r = -1; r < TN_RUNS; r++)
            for (int w = 0; w < 2; w++) {
                double start = tn_now();
                for (size_t i = 0; i < repeat; i++) {
                    tn_keep(tn_f32(&x));
                    float s = (w ? tn_dot : tn_dot_c)(tn_f32(&x),
                                                      tn_f32(&y), n);
                    tn_keep(&s);
                }
                double t = tn_now() - start;
                if (r >= 0)
                    sample[w][r] = t / ((double)repeat * (double)n);
            }
        for (int w = 0; w < 2; w++) {
            tn_stats s = tn_summary(sample[w], TN_RUNS);
            printf("%zu,%s,%.5f,%.5f,%.5f,%.5f\n", bytes,
                   w ? "library" : "plain C", s.median, s.q1, s.q3,
                   s.min);
        }
        fflush(stdout);
        tn_free(&x);
        tn_free(&y);
    }
    return 0;
}
