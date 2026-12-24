/* The variance of the same eight numbers at different distances from
   zero, with two formulas that are equal on paper. */
#include <stdio.h>

enum { N = 8 };

// ANCHOR: short
/* mean of the squares - square of the mean */
static float short_variance(const float *x)
{
    float sum = 0.0f, squares = 0.0f;
    for (int i = 0; i < N; i++) {
        sum += x[i];
        squares += x[i] * x[i];
    }
    return squares / N - (sum / N) * (sum / N);
}
// ANCHOR_END: short

/* mean of the squared distances from the mean */
static float long_variance(const float *x)
{
    float sum = 0.0f, squares = 0.0f;
    for (int i = 0; i < N; i++)
        sum += x[i];
    for (int i = 0; i < N; i++)
        squares += (x[i] - sum / N) * (x[i] - sum / N);
    return squares / N;
}

int main(void)
{
    static const float offset[] = { 0, 10, 100, 1000, 10000 };
    puts("offset      short    long");
    for (int o = 0; o < 5; o++) {
        float x[N];
        for (int i = 0; i < N; i++)
            x[i] = offset[o] + (float)(i - 4) / 8.0f;
        printf("%-7.0f%10.6f%10.6f\n", (double)offset[o],
               (double)short_variance(x), (double)long_variance(x));
    }
    return 0;
}
