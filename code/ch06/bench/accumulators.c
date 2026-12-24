/* A dot product in L1 with different numbers of accumulators. */
#include <stdio.h>

#include "../../ch03/peak.h"
#include "../lanes.h"
#include "bench.h"
#include "check.h"
#include "vec.h"

enum { N = 1920, REPEAT = 200, ADDS = 16 * 50000 };

// ANCHOR: dot
#define DOT(ACC)                                                       \
    TARGET static float dot_##ACC(const float *x, const float *y,      \
                                  float start)                         \
    {                                                                  \
        vec s[ACC];                                                    \
        for (int a = 0; a < ACC; a++)                                  \
            s[a] = SET1(start);                                        \
        for (size_t i = 0; i < N; i += ACC * LANES)                    \
            for (int a = 0; a < ACC; a++)                              \
                s[a] = FMA(s[a], LOAD(x + i + a * LANES),              \
                           LOAD(y + i + a * LANES));                   \
        for (int a = 1; a < ACC; a++)                                  \
            s[0] = ADD(s[0], s[a]);                                    \
        return sum_all(s[0]);                                          \
    }
DOT(1)
DOT(2)
DOT(4)
DOT(8)
DOT(12)
// ANCHOR_END: dot

static float dot_plain(const float *x, const float *y, float start)
{
    float sum = start;
    for (size_t i = 0; i < N; i++)
        sum += x[i] * y[i];
    return sum;
}

int main(void)
{
    /* next is 0 when a call does not depend on the one before it */
    static const struct {
        const char *name;
        float (*run)(const float *, const float *, float);
        float next;
    } way[] = {
        { "plain C", dot_plain, 1e-20f },
        { "1 separate", dot_1, 0.0f },
        { "1", dot_1, 1e-20f },
        { "2", dot_2, 1e-20f },
        { "4", dot_4, 1e-20f },
        { "8", dot_8, 1e-20f },
        { "12", dot_12, 1e-20f },
    };
    enum { WAYS = sizeof way / sizeof way[0] };
    if (tn_best_isa() == TN_ISA_C)
        return 1;
    tn_tensor x, y;
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ 1, N }));
    MUST(tn_create(&y, TN_F32, 2, (size_t[]){ 1, N }));
    MUST(tn_random(&x, 1));
    MUST(tn_random(&y, 2));
    double sample[WAYS + 1][TN_RUNS];
    for (int r = -1; r < TN_RUNS; r++)
        for (int w = 0; w <= WAYS; w++) {
            double start = tn_now(), count = ADDS;
            if (w == WAYS) { /* the length of a cycle */
                unsigned long n = add_chain(ADDS);
                tn_keep(&n);
            } else {
                // ANCHOR: calls
                float s = 0.0f;
                for (int i = 0; i < REPEAT; i++) {
                    float start = way[w].next == 0.0f ? 0.0f
                                                      : s * way[w].next;
                    tn_keep(tn_f32(&x));
                    s = way[w].run(tn_f32(&x), tn_f32(&y), start);
                    tn_keep(&s);
                }
                // ANCHOR_END: calls
                count = (double)REPEAT * N;
            }
            if (r >= 0)
                sample[w][r] = (tn_now() - start) / count;
        }
    printf("# lanes: %d\n", LANES);
    puts("accumulators,ns_per_element,q1,q3,min");
    for (int w = 0; w <= WAYS; w++) {
        tn_stats s = tn_summary(sample[w], TN_RUNS);
        printf("%s", w == WAYS ? "cycle" : way[w].name);
        printf(",%.5f,%.5f,%.5f,%.5f\n", s.median, s.q1, s.q3, s.min);
    }
    tn_free(&x);
    tn_free(&y);
    return 0;
}
