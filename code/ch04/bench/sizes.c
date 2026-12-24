/* The orders ijk and ikj for sizes around 1024, 16 rows of A. */
#include "../orders.h"
#include "bench.h"

enum { PART = 16 };

int main(void)
{
    static const size_t sizes[] = { 960, 976, 992, 1008, 1016, 1020, 1024,
                                    1028, 1032, 1040, 1056, 1072, 1088 };
    static const int which[2] = { 0, 2 };
    puts("n,order,median,q1,q3,min");
    for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
        size_t n = sizes[s];
        tn_tensor a = padded(n, n, 1), b = padded(n, n, 2);
        tn_tensor c = padded(n, n, 3);
        double sample[2][TN_RUNS];
        for (int r = -1; r < TN_RUNS; r++)
            for (int w = 0; w < 2; w++) {
                double start = tn_now();
                run_part(&orders[which[w]], PART, &c, &a, &b);
                double t = tn_now() - start;
                tn_keep(tn_f32(&c));
                if (r >= 0)
                    sample[w][r] = t / ((double)n * (double)n * PART);
            }
        for (int w = 0; w < 2; w++) {
            tn_stats x = tn_summary(sample[w], TN_RUNS);
            printf("%zu,%s,%.4f,%.4f,%.4f,%.4f\n", n,
                   orders[which[w]].name, x.median, x.q1, x.q3, x.min);
        }
        tn_free(&a);
        tn_free(&b);
        tn_free(&c);
    }
    return 0;
}
