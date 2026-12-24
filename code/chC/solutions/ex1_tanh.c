/* Solution C.1.
 *
 * The slope of tanh is 1 - tanh^2, so the result of the forward pass is
 * enough and z does not have to be kept.
 *
 * The common wrong answer is 1 - tanhf(h[i])^2, which applies tanh a
 * second time. Near 0 that is almost right, so a test with small
 * numbers may pass.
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

// ANCHOR: solution
void tanh_backward(const float *h, float *e, size_t n)
{
    for (size_t i = 0; i < n; i++)
        e[i] *= 1.0f - h[i] * h[i];
}
// ANCHOR_END: solution
