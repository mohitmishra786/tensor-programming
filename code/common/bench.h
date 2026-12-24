/* Timing. Chapter 3 explains each choice made here. */
#ifndef TN_BENCH_H
#define TN_BENCH_H

#include <stdlib.h>
#include <time.h>

// ANCHOR: now
/* Nanoseconds from a clock that no one adjusts. */
static inline double tn_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
}
// ANCHOR_END: now

// ANCHOR: keep
/* Tell the compiler that someone reads and writes the memory at p. The
   processor executes nothing for this. */
static inline void tn_keep(const void *p)
{
    __asm__ volatile("" : : "r"(p) : "memory");
}
// ANCHOR_END: keep

typedef struct {
    double median, q1, q3, min;
} tn_stats;

static inline int tn_compare_doubles(const void *x, const void *y)
{
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

// ANCHOR: summary
/* Sorts sample. The quartiles are the elements at n/4 and 3n/4. */
static inline tn_stats tn_summary(double *sample, size_t n)
{
    qsort(sample, n, sizeof *sample, tn_compare_doubles);
    double middle = n % 2 ? sample[n / 2]
                          : (sample[n / 2 - 1] + sample[n / 2]) / 2;
    return (tn_stats){ middle, sample[n / 4], sample[3 * n / 4],
                       sample[0] };
}
// ANCHOR_END: summary

// ANCHOR: measure
enum { TN_RUNS = 21 };

/* Call work(arg) once without timing it, then TN_RUNS times with. The
   result is in nanoseconds per call. */
static inline tn_stats tn_measure(void (*work)(void *), void *arg)
{
    double sample[TN_RUNS];
    work(arg);
    for (int r = 0; r < TN_RUNS; r++) {
        double start = tn_now();
        work(arg);
        sample[r] = tn_now() - start;
    }
    return tn_summary(sample, TN_RUNS);
}
// ANCHOR_END: measure

#endif
