/* OpenMP for the programs of chapter 8. The library also builds without
   it, these programs do not. */
#ifndef CH08_TEAM_H
#define CH08_TEAM_H

#ifndef _OPENMP
#error "Chapter 8 needs OpenMP: brew install libomp, or libomp-dev"
#endif
#include <omp.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* The first of n elements that belong to thread t. The elements of t end
   where those of t + 1 start. */
static inline size_t part(size_t n, int t, int threads)
{
    return n * (size_t)t / (size_t)threads;
}

/* num_threads asks for a number of threads, and OpenMP may give fewer.
   A measurement would then be wrong, so stop. */
static inline void need_threads(int count)
{
    int got = 0;
    omp_set_dynamic(0);
#pragma omp parallel num_threads(count)
#pragma omp single
    got = omp_get_num_threads();
    if (got != count) {
        fprintf(stderr, "needs %d threads and gets %d\n", count, got);
        exit(1);
    }
}

// ANCHOR: sleep
/* After a parallel region the threads of LLVM's runtime wait in a loop
   for 200 ms before they sleep. Call this before a measurement that
   uses fewer threads. */
static inline void let_threads_sleep(void)
{
    nanosleep(&(struct timespec){ 0, 300000000 }, NULL);
}
// ANCHOR_END: sleep

#endif
