/* Time per multiply-add of every loop order. Only the first PART steps
   of the outermost loop run, because each of them does the same work. */
#include "../orders.h"
#include "bench.h"

enum { PART = 32 };

int main(void)
{
    static const size_t size[][2] = { /* n and the distance of rows */
        { 1000, 1000 }, { 1024, 1024 }, { 1040, 1040 }, { 1024, 1040 },
    };
    printf("# ns per multiply-add, %d steps of the outermost loop\n",
           PART);
    puts("n,row,order,median,q1,q3,min");
    for (size_t s = 0; s < sizeof size / sizeof size[0]; s++) {
        size_t n = size[s][0], row = size[s][1];
        tn_tensor a = padded(n, row, 1), b = padded(n, row, 2);
        tn_tensor c = padded(n, row, 3);
        double sample[WITH_BT][TN_RUNS];
        double work = (double)n * (double)n * PART;
        for (int r = -1; r < TN_RUNS; r++)
            for (int o = 0; o < WITH_BT; o++) {
                double start = tn_now();
                run_part(&orders[o], PART, &c, &a, &b);
                double t = tn_now() - start;
                tn_keep(tn_f32(&c));
                if (r >= 0)
                    sample[o][r] = t / work;
            }
        for (int o = 0; o < WITH_BT; o++) {
            tn_stats x = tn_summary(sample[o], TN_RUNS);
            printf("%zu,%zu,%s,%.4f,%.4f,%.4f,%.4f\n", n, row,
                   orders[o].name, x.median, x.q1, x.q3, x.min);
        }
        fflush(stdout);
        tn_free(&a);
        tn_free(&b);
        tn_free(&c);
    }
    return 0;
}
