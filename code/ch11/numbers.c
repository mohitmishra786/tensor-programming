/* One row of floats, its int8 values, and what they stand for. */
#include "check.h"
#include "half.h"
#include "quant.h"

int main(void)
{
    static const float x[] = { 0.537f,  -1.213f, 0.034f,
                                2.54f,   -0.707f, 0.0f };
    enum { N = 6 };
    int8_t q[N];
    float scale = tn_q8_row(x, q, N), worst = 0.0f;
    printf("scale %.4f\n\n", (double)scale);
    puts("    x    x / scale  int8  int8 * scale   error");
    for (int i = 0; i < N; i++) {
        float back = (float)q[i] * scale;
        worst = fmaxf(worst, fabsf(back - x[i]));
        printf("%6.3f %10.2f %6d %11.2f %9.3f\n", (double)x[i],
               (double)(x[i] / scale), q[i], (double)back,
               (double)(back - x[i]));
    }
    printf("\nlargest error %.3f, half the scale %.3f\n", (double)worst,
           (double)scale / 2);
    return 0;
}
