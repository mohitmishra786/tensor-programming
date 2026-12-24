/* The clock rate, the latency of a fused multiply-add, and how many of
   them one core can do per cycle. */
#include <stdio.h>

#include "../peak.h"
#include "bench.h"

enum { STEPS = 1000000, ADDS = 16 * 250000 };
static volatile float x = 0.001f, y = 0.001f; /* not known in advance */

static void run_adds(void *unused)
{
    (void)unused;
    unsigned long n = add_chain(ADDS);
    tn_keep(&n);
}

static void run_one(void *unused)
{
    (void)unused;
    float s = peak_one(STEPS, x, y);
    tn_keep(&s);
}

static void run_many(void *unused)
{
    (void)unused;
    float s = peak_many(STEPS, x, y);
    tn_keep(&s);
}

static void report(const char *name, tn_stats s, double count)
{
    printf("%s,%.5f,%.5f,%.5f,%.5f\n", name, s.median / count,
           s.q1 / count, s.q3 / count, s.min / count);
}

int main(void)
{
    if (peak_lanes() == 0) {
        fputs("this machine has no AVX2 and FMA\n", stderr);
        return 1;
    }
    printf("# lanes: %d\n# accumulators: %d\n", peak_lanes(),
           peak_accumulators());
    puts("loop,median_ns,q1,q3,min");
    report("add", tn_measure(run_adds, NULL), ADDS);
    report("one", tn_measure(run_one, NULL), STEPS);
    double count = (double)STEPS * peak_accumulators();
    tn_stats many = tn_measure(run_many, NULL);
    report("many", many, count);
    report("add again", tn_measure(run_adds, NULL), ADDS);
    /* operations per nanosecond, so billions per second */
    printf("# measured: %.1f GFLOPS\n",
           2.0 * peak_lanes() * count / many.median);
    return 0;
}
