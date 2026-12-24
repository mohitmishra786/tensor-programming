/* Test for exercise 10.2. */
#include <math.h>
#include <stdio.h>

int gauss(const float *x, const float *w, float *y, size_t n, float *t,
          size_t spare);

enum { MOST = 1000, SPARE = 64 };

int main(void)
{
    static const size_t ns[] = { 0, 1, 7, 63, 64, 65, 128, 500, MOST };
    int failures = 0;
    for (size_t c = 0; c < sizeof ns / sizeof ns[0]; c++) {
        float x[MOST], w[MOST], y[MOST + 1], t[SPARE + 1];
        size_t n = ns[c];
        for (size_t i = 0; i < MOST; i++) {
            x[i] = (float)i / 200.0f - 2.0f;
            w[i] = (float)(i % 5) - 2.0f;
        }
        y[n] = t[SPARE] = 123.0f;
        int bad = !gauss(x, w, y, n, t, SPARE);
        for (size_t i = 0; i < n && !bad; i++) {
            double want = exp(-(double)x[i] * (double)x[i])
                          * (double)w[i];
            bad = !(fabs((double)y[i] - want) <= 1e-6);
        }
        if (bad || y[n] != 123.0f || t[SPARE] != 123.0f) {
            printf("FAIL n = %zu with %d spare floats\n", n, SPARE);
            failures++;
        }
    }
    printf("exercise 10.2: %d failures\n", failures);
    return failures != 0;
}
