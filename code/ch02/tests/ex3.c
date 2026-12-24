/* Test for exercise 2.3: the error stays within gamma(ceil(log2 n)). */
#include "check.h"

float sum_pairs(const float *x, size_t n);

int main(void)
{
    enum { MOST = 1 << 20 };
    tn_tensor t;
    int failures = 0;
    MUST(tn_create(&t, TN_F32, 2, (size_t[]){ 1, MOST }));
    for (int kind = 0; kind < 2; kind++) {
        if (kind == 0)
            MUST(tn_fill(&t, 0.1f));
        else
            MUST(tn_random(&t, 3));
        const float *x = tn_f32(&t);
        for (size_t n = 0; n <= MOST; n = n < 10 ? n + 1 : n * 2 - 3) {
            double exact = 0.0, size = 0.0, levels = 0.0;
            for (size_t i = 0; i < n; i++) {
                exact += x[i];
                size += fabs((double)x[i]);
            }
            for (size_t left = 1; left < n; left *= 2)
                levels++;
            double error = fabs(sum_pairs(x, n) - exact);
            double bound = tn_gamma(levels, 0x1p-24) * size
                           + 0x1p-40 * size; /* error of `exact` */
            if (!(error <= bound)) {
                printf("FAIL n=%zu: error %.3g, bound %.3g\n", n, error,
                       bound);
                failures++;
            }
        }
    }
    tn_free(&t);
    printf("exercise 2.3: %d failures\n", failures);
    return failures != 0;
}
