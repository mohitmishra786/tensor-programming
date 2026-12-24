/* Time the same short piece of work 1001 times, and print every time in
   the order in which it was taken. */
#include <stdio.h>

#include "bench.h"
#include "check.h"
#include "matmul.h"

enum { RUNS = 1001, SIDE = 64 };

int main(void)
{
    static double sample[RUNS];
    tn_tensor a, b, c;
    size_t shape[] = { SIDE, SIDE };
    MUST(tn_create(&a, TN_F32, 2, shape));
    MUST(tn_create(&b, TN_F32, 2, shape));
    MUST(tn_create(&c, TN_F32, 2, shape));
    MUST(tn_random(&a, 1));
    MUST(tn_random(&b, 2));
    MUST(tn_fill(&c, 0.0f));
    for (int r = 0; r < RUNS; r++) {
        double start = tn_now();
        MUST(tn_matmul_ikj(&c, &a, &b));
        sample[r] = tn_now() - start;
    }
    puts("run,us");
    for (int r = 0; r < RUNS; r++)
        printf("%d,%.3f\n", r + 1, sample[r] / 1e3);
    tn_free(&a);
    tn_free(&b);
    tn_free(&c);
    return 0;
}
