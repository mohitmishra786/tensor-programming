/* How fine is each clock, and what does it cost to read it? */
#include <stdio.h>

#include "bench.h"

static double read_clock(clockid_t id)
{
    struct timespec t;
    clock_gettime(id, &t);
    return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
}

static double read_cpu_clock(clockid_t id)
{
    (void)id;
    return (double)clock() * (1e9 / CLOCKS_PER_SEC);
}

static void probe(const char *name, double (*now)(clockid_t),
                  clockid_t id)
{
    enum { READS = 200000, STEPS = 1001 };
    static double step[STEPS];
    // ANCHOR: step
    for (int s = 0; s < STEPS; s++) {
        double before = now(id), after;
        do
            after = now(id);
        while (after == before);
        step[s] = after - before;
    }
    // ANCHOR_END: step
    double start = tn_now();
    for (int i = 0; i < READS; i++)
        now(id);
    double cost = (tn_now() - start) / READS;
    tn_stats s = tn_summary(step, STEPS);
    printf("%s,%.0f,%.0f,%.1f\n", name, s.min, s.median, cost);
}

int main(void)
{
    puts("clock,smallest_step_ns,median_step_ns,cost_ns");
    probe("CLOCK_MONOTONIC_RAW", read_clock, CLOCK_MONOTONIC_RAW);
    probe("CLOCK_MONOTONIC", read_clock, CLOCK_MONOTONIC);
    probe("CLOCK_REALTIME", read_clock, CLOCK_REALTIME);
    probe("clock()", read_cpu_clock, CLOCK_REALTIME);
    return 0;
}
