/* Short dot products, with a scalar tail and with a partial load. */
#include <stdio.h>

#include "../lanes.h"
#include "bench.h"
#include "check.h"
#include "isa.h"

enum { MOST = 48, REPEAT = 2000 };

// ANCHOR: scalar
TARGET __attribute__((noinline)) static float
dot_scalar_tail(const float *x, const float *y, size_t n)
{
    vec s = SET1(0.0f);
    size_t i = 0;
    for (; i + LANES <= n; i += LANES)
        s = FMA(s, LOAD(x + i), LOAD(y + i));
    float sum = sum_all(s);
    for (; i < n; i++)
        sum += x[i] * y[i];
    return sum;
}
// ANCHOR_END: scalar

// ANCHOR: partial
TARGET __attribute__((noinline)) static float
dot_partial_tail(const float *x, const float *y, size_t n)
{
    vec s = SET1(0.0f);
    size_t i = 0;
    for (; i + LANES <= n; i += LANES)
        s = FMA(s, LOAD(x + i), LOAD(y + i));
    if (i < n)
        s = FMA(s, load_part(x + i, n - i), load_part(y + i, n - i));
    return sum_all(s);
}
// ANCHOR_END: partial

int main(void)
{
    if (tn_best_isa() == TN_ISA_C)
        return 1;
    tn_tensor x, y;
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ 1, MOST }));
    MUST(tn_create(&y, TN_F32, 2, (size_t[]){ 1, MOST }));
    MUST(tn_random(&x, 1));
    MUST(tn_random(&y, 2));
    printf("# lanes: %d\n", LANES);
    puts("n,way,ns_per_call,q1,q3,min");
    for (size_t n = 1; n <= MOST; n++) {
        double sample[2][TN_RUNS];
        for (int r = -1; r < TN_RUNS; r++)
            for (int w = 0; w < 2; w++) {
                double start = tn_now();
                for (int i = 0; i < REPEAT; i++) {
                    tn_keep(tn_f32(&x));
                    float s = w ? dot_partial_tail(tn_f32(&x),
                                                   tn_f32(&y), n)
                                : dot_scalar_tail(tn_f32(&x),
                                                  tn_f32(&y), n);
                    tn_keep(&s);
                }
                double t = tn_now() - start;
                if (r >= 0)
                    sample[w][r] = t / REPEAT;
            }
        for (int w = 0; w < 2; w++) {
            tn_stats s = tn_summary(sample[w], TN_RUNS);
            printf("%zu,%s,%.4f,%.4f,%.4f,%.4f\n", n,
                   w ? "partial" : "scalar", s.median, s.q1, s.q3,
                   s.min);
        }
    }
    tn_free(&x);
    tn_free(&y);
    return 0;
}
