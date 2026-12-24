/* Exercise 3.1. Three broken benchmarks.
 *
 * Each function should return the time of one call of work(arg), in
 * nanoseconds. now() reads a clock. The test brings its own clock and
 * its own work, so that the right answer is known: 10 ns.
 *     make exercise CH=03 N=1
 * Repair each function. Its comment says what is special about the work
 * or the clock.
 */
typedef void (*work_fn)(void *arg);
typedef double (*now_fn)(void);

double time_cold(work_fn work, void *arg, now_fn now);
double time_noisy(work_fn work, void *arg, now_fn now);
double time_short(work_fn work, void *arg, now_fn now);

/* The first call is slower than the others. */
double time_cold(work_fn work, void *arg, now_fn now)
{
    double start = now();
    work(arg);
    return now() - start;
}

/* Up to one call in ten is interrupted and takes far too long. */
double time_noisy(work_fn work, void *arg, now_fn now)
{
    double start = now();
    for (int i = 0; i < 100; i++)
        work(arg);
    return (now() - start) / 100;
}

/* The clock moves in steps of 40 ns. */
double time_short(work_fn work, void *arg, now_fn now)
{
    double best = 1e30;
    for (int i = 0; i < 100; i++) {
        double start = now();
        work(arg);
        double t = now() - start;
        best = t < best ? t : best;
    }
    return best;
}
