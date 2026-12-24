/* Test for exercise 2.1. */
#include <math.h>
#include <stdio.h>

void worst_input(float *x, size_t n);

int main(void)
{
    enum { MOST = 1000 };
    static float x[MOST];
    int failures = 0;
    for (size_t n = 3; n <= MOST; n = n * 3 + 1) {
        worst_input(x, n);
        float sum = 0.0f;
        double exact = 0.0, lost = 0.0; /* Neumaier's sum, in double */
        int finite = 1;
        for (size_t i = 0; i < n; i++) {
            finite &= isfinite(x[i]) != 0;
            sum += x[i];
            double next = exact + x[i];
            lost += fabs(exact) >= fabs((double)x[i])
                        ? (exact - next) + x[i]
                        : (x[i] - next) + exact;
            exact = next;
        }
        exact += lost;
        double error = fabs(sum - exact);
        if (!finite || exact == 0.0 || !(error >= fabs(exact))) {
            printf("FAIL n=%zu: float sum %.9g, exact sum %.9g\n", n, sum,
                   exact);
            failures++;
        }
    }
    printf("exercise 2.1: %d failures\n", failures);
    return failures != 0;
}
