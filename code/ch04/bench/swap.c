/* A whole product of two 1024 x 1024 matrices, in two loop orders. */
#include "../orders.h"
#include "bench.h"

enum { N = 1024 };

int main(void)
{
    static const int which[2] = { 0, 2 }; /* ijk and ikj */
    double sample[2][TN_RUNS];
    tn_tensor a = padded(N, N, 1), b = padded(N, N, 2);
    tn_tensor c = padded(N, N, 3);
    for (int r = -1; r < TN_RUNS; r++)
        for (int w = 0; w < 2; w++) {
            double start = tn_now();
            run_part(&orders[which[w]], N, &c, &a, &b);
            double t = tn_now() - start;
            tn_keep(tn_f32(&c));
            if (r >= 0)
                sample[w][r] = t / 1e9;
        }
    puts("order,median_s,q1,q3,min");
    for (int w = 0; w < 2; w++) {
        tn_stats s = tn_summary(sample[w], TN_RUNS);
        printf("%s,%.4f,%.4f,%.4f,%.4f\n", orders[which[w]].name,
               s.median, s.q1, s.q3, s.min);
    }
    tn_free(&a);
    tn_free(&b);
    tn_free(&c);
    return 0;
}
