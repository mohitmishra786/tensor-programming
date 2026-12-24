/* Two loops for the compiler to report on. */
#include <stddef.h>

float dot(const float *x, const float *y, size_t n);
void axpy(float a, const float *restrict x, float *restrict y, size_t n);

float dot(const float *x, const float *y, size_t n)
{
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++)
        sum += x[i] * y[i];
    return sum;
}

void axpy(float a, const float *restrict x, float *restrict y, size_t n)
{
    for (size_t i = 0; i < n; i++)
        y[i] += a * x[i];
}
