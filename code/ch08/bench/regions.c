/* What it costs to start threads: a parallel region that does nothing,
   the same after a pause, a barrier, and pthread_create with
   pthread_join. The argument is the name of the compiler. */
#include "../team.h"
#include "bench.h"

#include <pthread.h>
#include <stdio.h>

enum { REGION, STATIC, DYNAMIC, PAUSE, BARRIER, CREATE, WAYS,
       REPEAT = 1000 };
static const char *const name[] = {
    "region", "static loop", "dynamic loop", "after a pause", "barrier",
    "create and join"
};

static void *nothing(void *arg)
{
    tn_keep(arg);
    return NULL;
}

static void create_and_join(int threads)
{
    pthread_t id[64];
    for (int t = 1; t < threads; t++)
        if (pthread_create(&id[t], NULL, nothing, NULL) != 0)
            exit(1);
    for (int t = 1; t < threads; t++)
        pthread_join(id[t], NULL);
}

static double once(int way, int threads)
{
    int repeat = way == PAUSE ? 1 : way == CREATE ? 100 : REPEAT;
    if (way == PAUSE) /* longer than the threads wait without sleeping */
        nanosleep(&(struct timespec){ 0, 400000000 }, NULL);
    double start = tn_now();
    if (way == BARRIER) {
#pragma omp parallel num_threads(threads)
        for (int i = 0; i < REPEAT; i++) {
#pragma omp barrier
        }
    }
    for (int i = 0; way != BARRIER && i < repeat; i++) {
        if (way == CREATE) {
            create_and_join(threads);
            continue;
        }
        if (way == STATIC) {
#pragma omp parallel for schedule(static) num_threads(threads)
            for (int j = 0; j < threads; j++)
                tn_keep(&repeat);
            continue;
        }
        if (way == DYNAMIC) {
#pragma omp parallel for schedule(dynamic) num_threads(threads)
            for (int j = 0; j < threads; j++)
                tn_keep(&repeat);
            continue;
        }
#pragma omp parallel num_threads(threads)
        tn_keep(&repeat);
    }
    return (tn_now() - start) / repeat;
}

int main(int argc, char **argv)
{
    int most = omp_get_max_threads();
    need_threads(most);
    if (argc < 2 || most > 64)
        return 1;
    for (int way = 0; way < WAYS; way++)
        for (int threads = 1; threads <= most; threads++) {
            double sample[TN_RUNS];
            once(way, threads);
            for (int r = 0; r < TN_RUNS; r++)
                sample[r] = once(way, threads);
            tn_stats t = tn_summary(sample, TN_RUNS);
            printf("%s,%s,%d,%.1f,%.1f,%.1f,%.1f\n", argv[1], name[way],
                   threads, t.median, t.q1, t.q3, t.min);
            fflush(stdout);
        }
    return 0;
}
