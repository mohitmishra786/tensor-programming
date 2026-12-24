/* Test bench.h: the summary on known numbers, and how often the work
   runs. Times are not tested, because they change. */
#include <stdio.h>

#include "../peak.h"
#include "bench.h"

static int failures;

static void expect(int ok, const char *what)
{
    if (!ok) {
        printf("FAIL %s\n", what);
        failures++;
    }
}

static void count(void *calls)
{
    ++*(int *)calls;
}

int main(void)
{
    double odd[] = { 5, 1, 4, 2, 1000 };
    tn_stats s = tn_summary(odd, 5);
    expect(s.median == 4 && s.min == 1, "odd number of samples");
    expect(s.q1 == 2 && s.q3 == 5, "quartiles");
    double even[] = { 4, 1, 3, 2 };
    expect(tn_summary(even, 4).median == 2.5, "even number of samples");
    double one[] = { 7 };
    expect(tn_summary(one, 1).median == 7, "one sample");

    int calls = 0;
    s = tn_measure(count, &calls);
    expect(calls == TN_RUNS + 1, "one warm-up call and 21 more");
    expect(s.min >= 0 && s.q1 <= s.median && s.median <= s.q3,
           "the clock does not run backwards");

    expect(add_chain(1600) == 1600, "the chain of additions");
    if (peak_lanes() > 0) {
        /* accumulator a starts at a and gains 100 * 0.5 * 2 */
        int n = peak_accumulators();
        expect(peak_one(100, 0.5f, 2.0f) == 101.0f, "one accumulator");
        expect(peak_many(100, 0.5f, 2.0f)
                   == (float)(100 * n + n * (n - 1) / 2),
               "many accumulators");
    }
    printf("bench.h: %d failures\n", failures);
    return failures != 0;
}
