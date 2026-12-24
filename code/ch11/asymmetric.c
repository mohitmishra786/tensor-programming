/* Numbers that are never negative, with and without a zero point. */
#include "check.h"
#include "quant.h"

enum { N = 1000 };

// ANCHOR: zero
/* q stands for (q - zero) * scale. The smallest x becomes 0 and the
   largest 255. */
static float with_zero(const float *x, uint8_t *q, int *zero, size_t n)
{
    float low = 0.0f, high = 0.0f; /* 0 must be exact */
    for (size_t i = 0; i < n; i++) {
        low = fminf(low, x[i]);
        high = fmaxf(high, x[i]);
    }
    float scale = (high - low) / 255.0f;
    *zero = (int)lrintf(-low / scale);
    for (size_t i = 0; i < n; i++) {
        long v = lrintf(x[i] / scale) + *zero;
        q[i] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
    }
    return scale;
}
// ANCHOR_END: zero

int main(void)
{
    static float x[N];
    static int8_t s[N];
    static uint8_t u[N];
    puts("range            scale   zero  largest error");
    for (int k = 0; k < 2; k++) {
        float low = k ? 0.0f : -1.0f, worst = 0.0f;
        for (int i = 0; i < N; i++)
            x[i] = low + (1.0f - low) * (float)i / (N - 1);
        float scale = tn_q8_row(x, s, N);
        for (int i = 0; i < N; i++)
            worst = fmaxf(worst, fabsf((float)s[i] * scale - x[i]));
        printf("%2.0f to 1  int8   %.4f     -  %.4f\n", (double)low,
               (double)scale, (double)worst);
        int zero;
        scale = with_zero(x, u, &zero, N);
        worst = 0.0f;
        for (int i = 0; i < N; i++)
            worst = fmaxf(worst,
                          fabsf((float)(u[i] - zero) * scale - x[i]));
        printf("         uint8  %.4f  %4d  %.4f\n", (double)scale, zero,
               (double)worst);
    }
    return 0;
}
