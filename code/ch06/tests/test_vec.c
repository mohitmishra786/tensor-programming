/* Every version of tn_dot and tn_axpy, for lengths from 0 to 300. The
   arrays end where readable memory ends, so one element too many stops
   the program. Their start moves with n and takes every alignment. */
#include "../guard.h"
#include "check.h"
#include "vec.h"

enum { MOST = 300 };

int main(void)
{
    float *end_x = guarded_end(MOST), *end_y = guarded_end(MOST + 1);
    float *before = malloc((MOST + 1) * sizeof *before);
    tn_tensor r;
    MUST(tn_create(&r, TN_F32, 2, (size_t[]){ 1, 2 * MOST + 2 }));
    int failures = 0;
    const tn_isa isa[2] = { TN_ISA_C, tn_best_isa() };
    for (int v = 0; v < 2; v++) {
        MUST(tn_use_isa(isa[v]));
        for (size_t n = 0; n <= MOST; n++) {
            float *x = end_x - n, *y = end_y - n;
            MUST(tn_random(&r, n));
            for (size_t i = 0; i < n; i++) {
                x[i] = tn_f32(&r)[i];
                before[i] = y[i] = tn_f32(&r)[MOST + i];
            }
            double sum = 0.0, size = 0.0;
            for (size_t i = 0; i < n; i++) {
                sum += (double)x[i] * y[i];
                size += fabs((double)x[i] * y[i]);
            }
            double bound = (tn_gamma((double)n + 1, 0x1p-24)
                            + tn_gamma((double)n + 1, 0x1p-53)) * size
                           + (double)n * 0x1p-149;
            float dot = tn_dot(x, y, n);
            if (!(fabs(dot - sum) <= bound)) {
                printf("FAIL %s dot, n=%zu: %.9g, expected %.9g\n",
                       tn_isa_name(isa[v]), n, dot, sum);
                failures++;
            }
            y[-1] = 42.0f; /* must stay */
            tn_axpy(1.7f, x, y, n);
            int bad = y[-1] != 42.0f;
            for (size_t i = 0; i < n; i++) {
                double exact = (double)1.7f * x[i] + before[i];
                double most = tn_gamma(2.5, 0x1p-24)
                              * (fabs((double)1.7f * x[i])
                                 + fabs((double)before[i]));
                bad |= !(fabs(y[i] - exact) <= most);
            }
            if (bad) {
                printf("FAIL %s axpy, n=%zu\n", tn_isa_name(isa[v]), n);
                failures++;
            }
        }
    }
    tn_free(&r);
    free(before);
    printf("vector loops, plain C and %s: %d failures\n",
           tn_isa_name(isa[1]), failures);
    return failures != 0;
}
