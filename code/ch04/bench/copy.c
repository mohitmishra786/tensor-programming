/* Copy a matrix, once as it is and once through a transposed view. */
#include "../orders.h"
#include "bench.h"

// ANCHOR: copy
/* dst and src have the same shape and any strides. */
static void copy(tn_tensor *dst, const tn_tensor *src)
{
    for (size_t i = 0; i < src->shape[0]; i++) {
        const float *from = tn_at(src, i, 0);
        float *to = tn_at(dst, i, 0);
        for (size_t j = 0; j < src->shape[1]; j++)
            to[(ptrdiff_t)j * dst->stride[1]]
                = from[(ptrdiff_t)j * src->stride[1]];
    }
}
// ANCHOR_END: copy

int main(void)
{
    static const size_t sizes[] = { 1000, 1024, 1040 };
    puts("n,source,median,q1,q3,min");
    for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
        size_t n = sizes[s];
        tn_tensor a = padded(n, n, 1), b = padded(n, n, 2), at;
        MUST(tn_transpose(&at, &a, 0, 1));
        const tn_tensor *source[2] = { &a, &at };
        double sample[2][TN_RUNS];
        for (int r = -1; r < TN_RUNS; r++)
            for (int w = 0; w < 2; w++) {
                double start = tn_now();
                copy(&b, source[w]);
                double t = tn_now() - start;
                tn_keep(tn_f32(&b));
                if (r >= 0)
                    sample[w][r] = t / ((double)n * (double)n);
            }
        for (int w = 0; w < 2; w++) {
            tn_stats x = tn_summary(sample[w], TN_RUNS);
            printf("%zu,%s,%.4f,%.4f,%.4f,%.4f\n", n,
                   w ? "transposed" : "as it is", x.median, x.q1, x.q3,
                   x.min);
        }
        tn_free(&a);
        tn_free(&b);
    }
    return 0;
}
