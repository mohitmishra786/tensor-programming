/* A triangle: row i has i + 1 elements. How to share the rows? */
#include "../team.h"
#include "bench.h"
#include "check.h"
#include "vec.h"

enum { ROWS = 4096, WAYS = 5 };
static const char *const name[] = { "static", "static, 1", "dynamic",
                                    "dynamic, 64", "guided" };

static void triangle(const float *x, const float *y, float *out, int way,
                     int threads)
{
    static const omp_sched_t kind[] = { omp_sched_static, omp_sched_static,
                                        omp_sched_dynamic,
                                        omp_sched_dynamic,
                                        omp_sched_guided };
    static const int chunk[] = { 0, 1, 1, 64, 0 };
    omp_set_schedule(kind[way], chunk[way]);
#pragma omp parallel for schedule(runtime) num_threads(threads)
    for (size_t i = 0; i < ROWS; i++)
        out[i] = tn_dot(x, y, i + 1);
}

int main(void)
{
    int most = omp_get_max_threads();
    need_threads(most);
    tn_tensor v;
    MUST(tn_create(&v, TN_F32, 2, (size_t[]){ 3, ROWS }));
    MUST(tn_fill(&v, 1.0f));
    float *x = tn_at(&v, 0, 0), *y = tn_at(&v, 1, 0);
    puts("schedule,threads,us,q1,q3,min");
    for (int threads = 1; threads <= most; threads++) {
        double sample[WAYS][TN_RUNS];
        for (int r = -1; r < TN_RUNS; r++)
            for (int w = 0; w < WAYS; w++) {
                double start = tn_now();
                triangle(x, y, tn_at(&v, 2, 0), w, threads);
                if (r >= 0)
                    sample[w][r] = (tn_now() - start) / 1000;
            }
        for (int w = 0; w < WAYS; w++) {
            tn_stats t = tn_summary(sample[w], TN_RUNS);
            printf("\"%s\",%d,%.1f,%.1f,%.1f,%.1f\n", name[w], threads,
                   t.median, t.q1, t.q3, t.min);
        }
        fflush(stdout);
    }
    tn_free(&v);
    return 0;
}
