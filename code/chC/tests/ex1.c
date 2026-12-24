/* Test for exercise C.1: compare with slopes in double precision. */
#include <math.h>
#include <stddef.h>
#include <stdio.h>

void tanh_forward(float *z, size_t n);
void tanh_backward(const float *h, float *e, size_t n);

int main(void)
{
    enum { N = 41 };
    float h[N], e[N];
    int failures = 0;
    for (int i = 0; i < N; i++) {
        h[i] = (float)(i - 20) / 5.0f;
        e[i] = 2.0f;
    }
    tanh_forward(h, N);
    tanh_backward(h, e, N);
    for (int i = 0; i < N; i++) {
        double z = (double)((float)(i - 20) / 5.0f), d = 1e-5;
        double want = 2.0 * (tanh(z + d) - tanh(z - d)) / (2.0 * d);
        if (!(fabs((double)e[i] - want) <= 1e-6)) { /* also a NaN */
            printf("FAIL at z = %.1f: %.6f, expected %.6f\n", z,
                   (double)e[i], want);
            failures++;
        }
    }
    printf("exercise C.1: %d failures\n", failures);
    return failures != 0;
}
