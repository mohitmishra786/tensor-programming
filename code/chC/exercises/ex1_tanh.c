/* Exercise C.1. Another function between the layers.
 *
 * z holds n numbers. Replace each by tanh(z), and multiply e, the
 * gradient for tanh(z), by the slope, so that it becomes the gradient
 * for z.
 *     make exercise CH=C N=1
 * The starter leaves the gradient as it is.
 */
#include <math.h>
#include <stddef.h>

void tanh_forward(float *z, size_t n);
void tanh_backward(const float *h, float *e, size_t n);

void tanh_forward(float *z, size_t n)
{
    for (size_t i = 0; i < n; i++)
        z[i] = tanhf(z[i]);
}

/* h is the result of tanh_forward. z is gone. */
void tanh_backward(const float *h, float *e, size_t n)
{
    (void)h;
    (void)e;
    (void)n;
}
