/* Solution 3.1.
 *
 * time_cold calls the work once before it starts the clock.
 *
 * time_noisy times each call on its own and takes the median. The mean
 * of 100 calls contains every interruption. A common wrong answer
 * repeats more often and still divides the total: the share of
 * interrupted calls stays the same, and so does the error.
 *
 * time_short puts many calls between two readings of the clock. A step
 * of 40 ns is then divided by 1000. The common wrong answer averages
 * many short intervals. That works only if the clock and the work do not
 * march in step, and the minimum of short intervals is always 0.
 *
 * Real work can have all three problems at once. bench.h handles the
 * first two. The third is left to the caller, who has to make the work
 * long enough.
 */
#include <stdlib.h>

typedef void (*work_fn)(void *arg);
typedef double (*now_fn)(void);

double time_cold(work_fn work, void *arg, now_fn now);
double time_noisy(work_fn work, void *arg, now_fn now);
double time_short(work_fn work, void *arg, now_fn now);

double time_cold(work_fn work, void *arg, now_fn now)
{
    work(arg);
    double start = now();
    work(arg);
    return now() - start;
}

static int by_value(const void *x, const void *y)
{
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

double time_noisy(work_fn work, void *arg, now_fn now)
{
    double sample[101];
    for (int i = 0; i < 101; i++) {
        double start = now();
        work(arg);
        sample[i] = now() - start;
    }
    qsort(sample, 101, sizeof sample[0], by_value);
    return sample[50];
}

double time_short(work_fn work, void *arg, now_fn now)
{
    enum { CALLS = 1000 };
    double start = now();
    for (int i = 0; i < CALLS; i++)
        work(arg);
    return (now() - start) / CALLS;
}
