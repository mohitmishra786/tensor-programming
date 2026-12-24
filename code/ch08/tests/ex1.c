/* Test for exercise 8.1. */
#include <stdint.h>
#include <stdio.h>

float sum_of_magnitudes(const float *x, size_t n, int threads,
                        uintptr_t *where);

int main(void)
{
    enum { N = 5000 };
    float x[N];
    int failures = 0;
    for (int i = 0; i < N; i++)
        x[i] = (float)(i % 2 ? i % 9 : -(i % 9));
    float want = 0.0f;
    for (int i = 0; i < N; i++)
        want += (float)(i % 9);
    for (int threads = 1; threads <= 4; threads++) {
        uintptr_t where[4] = { 0 };
        float sum = sum_of_magnitudes(x, N, threads, where);
        if (sum != want) {
            printf("FAIL %d threads: %f, not %f\n", threads, sum, want);
            failures++;
        }
        for (int t = 0; t < threads; t++)
            for (int u = 0; u < t; u++) {
                uintptr_t p = where[t] / 128;
                uintptr_t q = where[u] / 128;
                if (p == q || where[t] == 0 || where[u] == 0) {
                    printf("FAIL threads %d and %d of %d share 128 "
                           "bytes\n", u, t, threads);
                    failures++;
                }
            }
    }
    printf("exercise 8.1: %d failures\n", failures);
    return failures != 0;
}
