/* The spacing and the range of the 16-bit floats, and the error that
   each format makes with the same matrix. All sums are in double, so
   that only the format matters. */
#include "check.h"
#include "half.h"
#include "quant.h"

enum { ROWS = 64, COLS = 768 };

/* Element (i, j) as a double, for each of the three float types. */
static double value(const tn_tensor *t, size_t i, size_t j)
{
    size_t at = i * COLS + j;
    if (t->dtype == TN_F16)
        return (double)tn_from_f16(((const uint16_t *)t->data)[at]);
    if (t->dtype == TN_BF16)
        return (double)tn_from_bf16(((const uint16_t *)t->data)[at]);
    return (double)tn_f32(t)[at];
}

/* The root of the mean square of the error in w * x, relative to that
   of the exact result. */
static void report(const char *name, const tn_tensor *w,
                   const tn_tensor *exact, const float *x)
{
    double error = 0.0, size = 0.0, weight = 0.0;
    for (size_t i = 0; i < ROWS; i++) {
        double y = 0.0, y0 = 0.0, d = 0.0, all = 0.0;
        for (size_t j = 0; j < COLS; j++) {
            double v = value(w, i, j), v0 = value(exact, i, j);
            y += v * (double)x[j];
            y0 += v0 * (double)x[j];
            d += (v - v0) * (v - v0);
            all += v0 * v0;
        }
        error += (y - y0) * (y - y0);
        size += y0 * y0;
        weight = fmax(weight, sqrt(d / all));
    }
    printf("%-16s %9.1e %17.1e\n", name, sqrt(error / size), weight);
}

int main(void)
{
    puts("format     bits  next after 1    largest");
    printf("f32          32       %.1e    %.1e\n", 0x1p-23,
           (double)0x1.fffffep127f);
    printf("half         16       %.1e    %.0f\n",
           (double)(tn_from_f16(0x3c01) - 1.0f),
           (double)tn_from_f16(0x7bff));
    printf("bfloat16     16       %.1e    %.1e\n",
           (double)(tn_from_bf16(0x3f81) - 1.0f),
           (double)tn_from_bf16(0x7f7f));

    tn_tensor w, x, half, brain, whole, back;
    size_t shape[] = { ROWS, COLS };
    MUST(tn_create(&w, TN_F32, 2, shape));
    MUST(tn_create(&back, TN_F32, 2, shape));
    MUST(tn_create(&half, TN_F16, 2, shape));
    MUST(tn_create(&brain, TN_BF16, 2, shape));
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ 1, COLS }));
    MUST(tn_random(&w, 1));
    MUST(tn_random(&x, 2));
    /* the rows have different sizes, from 1 down to 1/16 */
    for (size_t i = 0; i < ROWS; i++)
        for (size_t j = 0; j < COLS; j++)
            *tn_at(&w, i, j) /= (float)(1 << i % 5);
    MUST(tn_convert(&half, &w));
    MUST(tn_convert(&brain, &w));

    puts("\nweights          error of w * x   worst row of w");
    report("half", &half, &w, tn_f32(&x));
    report("bfloat16", &brain, &w, tn_f32(&x));
    tn_q8 q;
    MUST(tn_q8_create(&q, &w));
    for (size_t i = 0; i < ROWS; i++)
        for (size_t j = 0; j < COLS; j++)
            *tn_at(&back, i, j) = tn_f32(&q.scale)[i]
                * (float)((const int8_t *)q.data.data)[i * COLS + j];
    report("int8, row scale", &back, &w, tn_f32(&x));
    /* the whole matrix as one row */
    size_t all = ROWS * COLS;
    int8_t *flat = q.data.data;
    float scale = tn_q8_row(tn_f32(&w), flat, all);
    for (size_t i = 0; i < all; i++)
        tn_f32(&back)[i] = scale * (float)flat[i];
    MUST(tn_reshape(&whole, &back, 2, shape));
    report("int8, one scale", &whole, &w, tn_f32(&x));
    tn_q8_free(&q);
    tn_free(&w);
    tn_free(&x);
    tn_free(&half);
    tn_free(&brain);
    tn_free(&back);
    return 0;
}
