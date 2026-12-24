/* The library's kernel for slivers of different length k, in L1. */
#include "../../ch03/peak.h"
#include "../../ch06/lanes.h"
#include "bench.h"
#include "check.h"
#include "pack.h"

enum { MOST = 512, STEPS = 1 << 16 };

int main(void)
{
    static const size_t ks[] = { 1,  2,  4,   8,   16,
                                 32, 64, 128, 256, 512 };
    enum { KS = sizeof ks / sizeof ks[0] };
    if (tn_best_isa() == TN_ISA_C)
        return 1;
    const tn_kernel *kernel = tn_current_kernel();
    size_t tile = kernel->mr * kernel->nr;
    tn_tensor a, b, c;
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ MOST, kernel->mr }));
    MUST(tn_create(&b, TN_F32, 2, (size_t[]){ MOST, kernel->nr }));
    MUST(tn_create(&c, TN_F32, 2, (size_t[]){ kernel->mr, 16 }));
    MUST(tn_random(&a, 1));
    MUST(tn_random(&b, 2));
    MUST(tn_fill(&c, 0.0f));
    double sample[KS + 1][TN_RUNS];
    for (int r = -1; r < TN_RUNS; r++)
        for (int w = 0; w <= KS; w++) {
            double start = tn_now(), work;
            if (w == KS) {
                float s = peak_many(STEPS, 1e-3f, 1e-3f);
                tn_keep(&s);
                work = (double)STEPS * peak_accumulators() * LANES;
            } else {
                size_t calls = 100000 / (ks[w] + 4);
                for (size_t i = 0; i < calls; i++)
                    kernel->run(ks[w], tn_f32(&a), tn_f32(&b),
                                tn_f32(&c), 16);
                work = (double)calls * (double)(ks[w] * tile);
            }
            if (r >= 0)
                sample[w][r] = (tn_now() - start) / work;
        }
    puts("k,ns_per_multiply_add,q1,q3,min");
    for (int w = 0; w <= KS; w++) {
        tn_stats s = tn_summary(sample[w], TN_RUNS);
        if (w == KS)
            printf("peak");
        else
            printf("%zu", ks[w]);
        printf(",%.5f,%.5f,%.5f,%.5f\n", s.median, s.q1, s.q3, s.min);
    }
    tn_free(&a);
    tn_free(&b);
    tn_free(&c);
    return 0;
}
