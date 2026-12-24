/* Test for exercise 10.1. */
#include <math.h>
#include <stdio.h>

void too_large(float *x, size_t n);
void too_small(float *x, size_t n);
void lost(float *x, size_t n);

enum { N = 10 };

/* Run the naive softmax. Returns the number of NaNs, or -1 if the input
   breaks the rules. *error gets the error of the largest result. */
static int naive(void (*fill)(float *, size_t), double *error)
{
    float x[N], y[N], sum = 0.0f, most = 0.0f;
    double top = -INFINITY, exact = 0.0;
    int nans = 0;
    fill(x, N);
    for (int i = 0; i < N; i++) {
        if (!(fabsf(x[i]) <= 200.0f))
            return -1;
        top = fmax(top, (double)x[i]);
        y[i] = expf(x[i]);
        sum += y[i];
    }
    for (int i = 0; i < N; i++) {
        exact += exp((double)x[i] - top);
        y[i] /= sum;
        nans += isnan(y[i]);
        most = fmaxf(most, y[i]);
    }
    *error = fabs((double)most * exact - 1.0);
    return nans;
}

int main(void)
{
    double error = 0.0;
    int failures = 0, n = naive(too_large, &error);
    if (n < 1) {
        printf("FAIL too_large: %d NaNs\n", n);
        failures++;
    }
    n = naive(too_small, &error);
    if (n != N) {
        printf("FAIL too_small: %d NaNs\n", n);
        failures++;
    }
    n = naive(lost, &error);
    if (n != 0 || !(error > 0.01)) {
        printf("FAIL lost: %d NaNs, error %.4f\n", n, error);
        failures++;
    }
    printf("exercise 10.1: %d failures\n", failures);
    return failures != 0;
}
