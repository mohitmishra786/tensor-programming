/* A softmax that follows the formula, and the one of the library. */
#include "check.h"
#include "nn.h"

// ANCHOR: naive
static void naive_softmax(float *x, size_t n)
{
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        x[i] = expf(x[i]);
        sum += x[i];
    }
    for (size_t i = 0; i < n; i++)
        x[i] /= sum;
}
// ANCHOR_END: naive

int main(void)
{
    puts("input                 by the formula          tn_softmax");
    for (int start = -120; start <= 120; start += 60) {
        float x[3], y[3];
        for (int i = 0; i < 3; i++)
            x[i] = y[i] = (float)(start + i);
        printf("%5.0f %4.0f %4.0f", (double)x[0], (double)x[1],
               (double)x[2]);
        naive_softmax(x, 3);
        tn_softmax(y, 3);
        for (int i = 0; i < 3; i++)
            /* the sign of a NaN differs between processors */
            if (isnan(x[i]))
                printf("%s", i ? "    nan" : "         nan");
            else
                printf("%*.3f", i ? 7 : 12, (double)x[i]);
        printf("%9.3f %.3f %.3f\n", (double)y[0], (double)y[1],
               (double)y[2]);
    }
    return 0;
}
