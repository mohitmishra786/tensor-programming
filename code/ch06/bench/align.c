/* A dot product in L1 whose vectors start at different distances from a
   cache line. */
#include <stdio.h>

#include "bench.h"
#include "check.h"
#include "vec.h"

enum { N = 1920, REPEAT = 200 };

int main(void)
{
    static const size_t shift[] = { 0, 1, 2, 4, 8, 12, 16 };
    enum { WAYS = sizeof shift / sizeof shift[0] };
    tn_tensor x, y;
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ 1, N + 16 }));
    MUST(tn_create(&y, TN_F32, 2, (size_t[]){ 1, N + 16 }));
    MUST(tn_random(&x, 1));
    MUST(tn_random(&y, 2));
    double sample[WAYS][TN_RUNS];
    for (int r = -1; r < TN_RUNS; r++)
        for (int w = 0; w < WAYS; w++) {
            double start = tn_now();
            for (int i = 0; i < REPEAT; i++) {
                tn_keep(tn_f32(&x));
                float s = tn_dot(tn_f32(&x) + shift[w],
                                 tn_f32(&y) + shift[w], N);
                tn_keep(&s);
            }
            double t = tn_now() - start;
            if (r >= 0)
                sample[w][r] = t / ((double)REPEAT * N);
        }
    puts("shift_bytes,ns_per_element,q1,q3,min");
    for (int w = 0; w < WAYS; w++) {
        tn_stats s = tn_summary(sample[w], TN_RUNS);
        printf("%zu,%.5f,%.5f,%.5f,%.5f\n", 4 * shift[w], s.median, s.q1,
               s.q3, s.min);
    }
    tn_free(&x);
    tn_free(&y);
    return 0;
}
