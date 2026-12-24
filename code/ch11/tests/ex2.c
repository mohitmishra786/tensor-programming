/* Test for exercise 11.2. Converts the matrices and measures. */
#include "check.h"
#include "quant.h"

double gain_of_row_scales(const tn_tensor *w);

enum { ROWS = 32, COLS = 1024 };

static double error(const float *w, const int8_t *q, float scale,
                    size_t n)
{
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)q[i] * (double)scale - (double)w[i];
        sum += d * d;
    }
    return sum;
}

int main(void)
{
    static int8_t q[ROWS * COLS];
    static const char *const name[] = { "equal rows", "a large row",
                                        "a large column" };
    int failures = 0;
    for (int kind = 0; kind < 3; kind++) {
        tn_tensor w;
        MUST(tn_create(&w, TN_F32, 2, (size_t[]){ ROWS, COLS }));
        MUST(tn_random(&w, 1));
        for (size_t i = 0; i < ROWS; i++)
            for (size_t j = 0; j < COLS; j++)
                if (kind == 1)
                    *tn_at(&w, i, j) *= i == 3 ? 20.0f
                                               : 1.0f + (float)(i % 4);
                else if (kind == 2 && j == 3)
                    *tn_at(&w, i, j) =
                        copysignf(20.0f, *tn_at(&w, i, j));
        double one = 0.0, rows = 0.0;
        float scale = tn_q8_row(tn_f32(&w), q, ROWS * COLS);
        one = error(tn_f32(&w), q, scale, ROWS * COLS);
        for (size_t i = 0; i < ROWS; i++) {
            scale = tn_q8_row(tn_at(&w, i, 0), q, COLS);
            rows += error(tn_at(&w, i, 0), q, scale, COLS);
        }
        double got = gain_of_row_scales(&w);
        printf("%-15s your gain %6.2f, measured %6.2f\n", name[kind],
               got, one / rows);
        if (!(got > 0.8 * one / rows && got < 1.25 * one / rows)) {
            puts("FAIL");
            failures++;
        }
        tn_free(&w);
    }
    printf("exercise 11.2: %d failures\n", failures);
    return failures != 0;
}
