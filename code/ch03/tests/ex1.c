/* Test for exercise 3.1, with a clock that the work moves forward. */
#include <math.h>
#include <stdio.h>

typedef void (*work_fn)(void *arg);
typedef double (*now_fn)(void);

double time_cold(work_fn work, void *arg, now_fn now);
double time_noisy(work_fn work, void *arg, now_fn now);
double time_short(work_fn work, void *arg, now_fn now);

static double true_time;
static long calls;

static double exact_clock(void)
{
    return true_time;
}

static double coarse_clock(void)
{
    return floor(true_time / 40) * 40;
}

static void cold(void *arg)
{
    (void)arg;
    true_time += calls++ == 0 ? 500 : 10;
}

static void noisy(void *arg)
{
    (void)arg;
    true_time += calls++ % 10 == 3 ? 5000 : 10;
}

static void steady(void *arg)
{
    (void)arg;
    calls++;
    true_time += 10;
}

static int check(const char *name, double got)
{
    if (fabs(got - 10) <= 0.5)
        return 0;
    printf("FAIL %s: %g ns, expected 10\n", name, got);
    return 1;
}

int main(void)
{
    int failures = 0;
    true_time = calls = 0;
    failures += check("time_cold", time_cold(cold, NULL, exact_clock));
    true_time = calls = 0;
    failures += check("time_noisy",
                      time_noisy(noisy, NULL, exact_clock));
    true_time = calls = 0;
    failures += check("time_short",
                      time_short(steady, NULL, coarse_clock));
    printf("exercise 3.1: %d failures\n", failures);
    return failures != 0;
}
