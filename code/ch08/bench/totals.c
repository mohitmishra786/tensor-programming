/* Adding floats that are close to the processor, in the ways of
   totals.c. Every thread gets the same number of them. */
#include "../totals.h"
#include "../team.h"
#include "bench.h"
#include "check.h"

enum { ADJACENT, APART64, APART128, LOCAL, REDUCTION, ATOMIC,
       OWN_ADJACENT, OWN_APART, WAYS };
static const char *const name[] = { "adjacent", "64 bytes apart",
                                    "128 bytes apart", "local variable",
                                    "reduction", "atomic",
                                    "own atomic, adjacent",
                                    "own atomic, apart" };

static float add(int way, const float *v, size_t n, float *totals,
                 int threads)
{
    switch (way) {
    case ADJACENT: return add_in_array(v, n, totals, 1, threads);
    case APART64: return add_in_array(v, n, totals, 16, threads);
    case APART128: return add_in_array(v, n, totals, 32, threads);
    case LOCAL: return add_in_local(v, n, threads);
    case REDUCTION: return add_reduction(v, n, threads);
    case ATOMIC: return add_atomic(v, n, threads);
    case OWN_ADJACENT: return add_in_array_atomic(v, n, totals, 1, threads);
    default: return add_in_array_atomic(v, n, totals, 32, threads);
    }
}

int main(void)
{
    enum { EACH = 16384 };
    int most = omp_get_max_threads();
    need_threads(most);
    tn_tensor x, totals;
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ (size_t)most, EACH }));
    MUST(tn_create(&totals, TN_F32, 2, (size_t[]){ (size_t)most, 32 }));
    MUST(tn_fill(&x, 1.0f));
    const float *v = tn_f32(&x);
    puts("way,threads,ns_per_addition_and_thread,q1,q3,min");
    for (int threads = 1; threads <= most; threads++) {
        double sample[WAYS][TN_RUNS];
        size_t n = (size_t)threads * EACH;
        for (int r = -1; r < TN_RUNS; r++)
            for (int w = 0; w < WAYS; w++) {
                double start = tn_now();
                float sum = add(w, v, n, tn_f32(&totals), threads);
                double time = tn_now() - start;
                if (sum != (float)n)
                    return 1;
                if (r >= 0)
                    sample[w][r] = time / EACH;
            }
        for (int w = 0; w < WAYS; w++) {
            tn_stats t = tn_summary(sample[w], TN_RUNS);
            printf("\"%s\",%d,%.4f,%.4f,%.4f,%.4f\n", name[w], threads,
                   t.median, t.q1, t.q3, t.min);
        }
        fflush(stdout);
    }
    tn_free(&x);
    tn_free(&totals);
    return 0;
}
