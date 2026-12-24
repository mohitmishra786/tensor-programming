/* How large do the errors get, compared with the bound? Every number
   printed is a multiple of u * (|x0 * y0| + |x1 * y1| + ...). */
#include "check.h"
#include "sums.h"

typedef float (*dot_fn)(const float *, const float *, size_t);

int main(void)
{
    enum { TRIALS = 100, LARGEST = 1 << 18 };
    static const dot_fn dot[3] = { dot_chain, dot_eight, dot_kahan };
    tn_tensor x, y;
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ 1, LARGEST }));
    MUST(tn_create(&y, TN_F32, 2, (size_t[]){ 1, LARGEST }));
    const float *a = tn_f32(&x), *b = tn_f32(&y);
    puts("     n    bound     chain  8 sums   Kahan");
    for (size_t n = 16; n <= LARGEST; n *= 16 / (n >= 65536 ? 4 : 1)) {
        double worst[3] = { 0 };
        x.shape[1] = y.shape[1] = n;
        for (uint64_t trial = 0; trial < TRIALS; trial++) {
            double exact = 0.0, size = 0.0;
            MUST(tn_random(&x, 2 * trial));
            MUST(tn_random(&y, 2 * trial + 1));
            for (size_t i = 0; i < n; i++) {
                double term = (double)a[i] * b[i];
                exact += term;
                size += fabs(term);
            }
            for (int v = 0; v < 3; v++) {
                double error = fabs(dot[v](a, b, n) - exact);
                worst[v] = fmax(worst[v], error / size / 0x1p-24);
            }
        }
        printf("%6zu  %7.0f  %8.2f  %6.2f  %6.2f\n", n,
               tn_gamma((double)n, 0x1p-24) / 0x1p-24, worst[0],
               worst[1], worst[2]);
    }
    tn_free(&x);
    tn_free(&y);
    return 0;
}
