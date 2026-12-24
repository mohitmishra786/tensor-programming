/* One loop, timed in three ways that look equally reasonable. */
#include <stdio.h>

#include "bench.h"

enum { N = 16 * 1024 * 1024, RUNS = 21 };

// ANCHOR: loop
static float sum_squares(const float *x)
{
    float s[8] = { 0 };
    for (size_t i = 0; i < N; i += 8)
        for (size_t l = 0; l < 8; l++)
            s[l] += x[i + l] * x[i + l];
    return s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
}
// ANCHOR_END: loop

int main(void)
{
    /* 64 MiB: large enough that glibc asks the kernel for new memory
       each time and does not reuse the block that was just freed */
    double sample[3][RUNS];
    for (int r = 0; r < RUNS; r++) {
        // ANCHOR: ways
        float *x = calloc(N, sizeof *x);
        if (x == NULL)
            return 1;
        double t0 = tn_now();
        float first = sum_squares(x); /* the first pass over x */
        tn_keep(&first);
        double t1 = tn_now();
        float second = sum_squares(x); /* the second pass */
        tn_keep(&second);
        double t2 = tn_now();
        sum_squares(x); /* a third pass, and no one asks for the sum */
        double t3 = tn_now();
        free(x);
        // ANCHOR_END: ways
        sample[0][r] = t1 - t0;
        sample[1][r] = t2 - t1;
        sample[2][r] = t3 - t2;
    }
    static const char *const name[] = { "first pass", "second pass",
                                        "result not used" };
    puts("way,median_ms,q1,q3,min");
    for (int v = 0; v < 3; v++) {
        tn_stats s = tn_summary(sample[v], RUNS);
        printf("%s,%.4f,%.4f,%.4f,%.4f\n", name[v], s.median / 1e6,
               s.q1 / 1e6, s.q3 / 1e6, s.min / 1e6);
    }
    return 0;
}
