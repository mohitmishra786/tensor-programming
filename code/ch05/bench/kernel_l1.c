/* Are the two kernels equally fast when nothing can miss?
   Both work on the same 24 KiB or less, over and over. If their times
   differ here, the compiler treated them differently, and comparing
   the unpacked with the packed product says nothing about packing. */
#include "bench.h"
#include "variants.h"

enum { RUNS = 21, K = 256, CALLS = 2000 };

int main(int argc, char **argv)
{
    const char *compiler = argc > 1 ? argv[1] : "cc";
    tn_tensor a = matrix(TN_MR, K, 1), b = matrix(K, TN_NR, 2);
    tn_tensor c = matrix(TN_MR, TN_NR, 3);
    double sample[2][RUNS], work = (double)TN_MR * TN_NR * K * CALLS;
    for (int r = -1; r < RUNS; r++)
        for (int v = 0; v < 2; v++) {
            double start = tn_now();
            for (int i = 0; i < CALLS; i++)
                if (v == 0)
                    tn_kernel_c(K, tn_f32(&a), tn_f32(&b), tn_f32(&c),
                                TN_NR);
                else
                    kernel_in_place(K, tn_f32(&a), K, tn_f32(&b), TN_NR,
                                    tn_f32(&c), TN_NR);
            if (r >= 0)
                sample[v][r] = (tn_now() - start) / work;
        }
    for (int v = 0; v < 2; v++) {
        tn_stats x = tn_summary(sample[v], RUNS);
        printf("%s,%s,%.4f,%.4f,%.4f,%.4f\n", compiler,
               v == 0 ? "packed" : "in place", x.median, x.q1, x.q3,
               x.min);
    }
    tn_free(&a);
    tn_free(&b);
    tn_free(&c);
    return 0;
}
