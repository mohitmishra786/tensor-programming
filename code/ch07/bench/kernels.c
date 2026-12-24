/* Kernels of different shapes on slivers in L1, against the peak of
   chapter 3. Usage: kernels COMPILER */
#include "../../ch03/peak.h"
#include "../auto.h"
#include "../shapes.h"
#include "bench.h"
#include "check.h"
#include "pack.h"

KERNEL(4, 1)
KERNEL(4, 2)
KERNEL(8, 1)
KERNEL(12, 1)
KERNEL(4, 3)
KERNEL(6, 2)
KERNEL(7, 2)
KERNEL(8, 2)
KERNEL(12, 2)
KERNEL(8, 3)
KERNEL(10, 3)

typedef void (*run_fn)(size_t, const float *, const float *, float *,
                       ptrdiff_t);

enum { K = 256, CALLS = 1000, MOST = 32, STEPS = 1 << 16 };

int main(int argc, char **argv)
{
    if (tn_best_isa() == TN_ISA_C)
        return 1;
    const tn_kernel *lib = tn_current_kernel();
    const struct {
        const char *name;
        run_fn run;
        size_t mr, nr;
    } way[] = {
        { "plain C", tn_kernel_c, TN_MR, TN_NR },
        { "C with FMA", kernel_auto, lib->mr, lib->nr },
        { "arrays", kernel_arrays, lib->mr, lib->nr },
        { "library", lib->run, lib->mr, lib->nr },
        { "4 x 1", kernel_4_1, 4, 1 * LANES },
        { "4 x 2", kernel_4_2, 4, 2 * LANES },
        { "8 x 1", kernel_8_1, 8, 1 * LANES },
        { "12 x 1", kernel_12_1, 12, 1 * LANES },
        { "4 x 3", kernel_4_3, 4, 3 * LANES },
        { "6 x 2", kernel_6_2, 6, 2 * LANES },
        { "7 x 2", kernel_7_2, 7, 2 * LANES },
        { "8 x 2", kernel_8_2, 8, 2 * LANES },
        { "12 x 2", kernel_12_2, 12, 2 * LANES },
        { "8 x 3", kernel_8_3, 8, 3 * LANES },
        { "10 x 3", kernel_10_3, 10, 3 * LANES },
    };
    enum { WAYS = sizeof way / sizeof way[0] };
    tn_tensor a, b, c;
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ K, MOST }));
    MUST(tn_create(&b, TN_F32, 2, (size_t[]){ K, MOST }));
    MUST(tn_create(&c, TN_F32, 2, (size_t[]){ MOST, MOST }));
    MUST(tn_random(&a, 1));
    MUST(tn_random(&b, 2));
    MUST(tn_fill(&c, 0.0f));
    double sample[WAYS + 1][TN_RUNS];
    for (int r = -1; r < TN_RUNS; r++)
        for (int w = 0; w <= WAYS; w++) {
            double start = tn_now(), work;
            if (w == WAYS) {
                float s = peak_many(STEPS, 1e-3f, 1e-3f);
                tn_keep(&s);
                work = (double)STEPS * peak_accumulators() * LANES;
            } else {
                for (int i = 0; i < CALLS; i++)
                    way[w].run(K, tn_f32(&a), tn_f32(&b), tn_f32(&c),
                               MOST);
                work = (double)CALLS * K
                       * (double)(way[w].mr * way[w].nr);
            }
            if (r >= 0)
                sample[w][r] = (tn_now() - start) / work;
        }
    for (int w = 0; w <= WAYS; w++) {
        tn_stats s = tn_summary(sample[w], TN_RUNS);
        printf("%s,%s", argc > 1 ? argv[1] : "cc",
               w == WAYS ? "peak,0,0" : way[w].name);
        if (w < WAYS)
            printf(",%zu,%zu", way[w].mr, way[w].nr);
        printf(",%.5f,%.5f,%.5f,%.5f\n", s.median, s.q1, s.q3, s.min);
    }
    tn_free(&a);
    tn_free(&b);
    tn_free(&c);
    return 0;
}
