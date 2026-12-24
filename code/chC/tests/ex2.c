/* Test for exercise C.2: compare with slopes in double precision. */
#include "check.h"

void shared_gradient(const tn_tensor *w, size_t token, const float *e,
                     tn_tensor *g);

enum { ROWS = 5, COLS = 3, TOKEN = 2 };

/* The sum of e[i] * y[i], with d added to one weight */
static double loss(const tn_tensor *w, const float *e, size_t at,
                   double d)
{
    double v[ROWS * COLS], sum = 0.0;
    for (size_t i = 0; i < ROWS * COLS; i++)
        v[i] = (double)tn_f32(w)[i] + (i == at ? d : 0.0);
    for (size_t i = 0; i < ROWS; i++)
        for (size_t j = 0; j < COLS; j++)
            sum += (double)e[i] * v[TOKEN * COLS + j] * v[i * COLS + j];
    return sum;
}

int main(void)
{
    static const float e[ROWS] = { 0.5f, -1.0f, 0.25f, 2.0f, -0.75f };
    int failures = 0;
    tn_tensor w, g;
    MUST(tn_create(&w, TN_F32, 2, (size_t[]){ ROWS, COLS }));
    MUST(tn_create(&g, TN_F32, 2, (size_t[]){ ROWS, COLS }));
    MUST(tn_random(&w, 5));
    MUST(tn_fill(&g, 0.0f));
    shared_gradient(&w, TOKEN, e, &g);
    for (size_t i = 0; i < ROWS * COLS; i++) {
        double want = (loss(&w, e, i, 1e-4) - loss(&w, e, i, -1e-4))
                      / 2e-4;
        double got = (double)tn_f32(&g)[i];
        if (!(fabs(got - want) <= 1e-5)) { /* also a NaN */
            printf("FAIL row %zu, column %zu: %.5f, expected %.5f\n",
                   i / COLS, i % COLS, got, want);
            failures++;
        }
    }
    tn_free(&w);
    tn_free(&g);
    printf("exercise C.2: %d failures\n", failures);
    return failures != 0;
}
