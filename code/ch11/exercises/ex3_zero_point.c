/* Exercise 11.3. A dot product with a zero point.
 *
 * x is stored in unsigned bytes. The byte u stands for the integer
 * u - zero. w is stored in signed bytes. Return the sum of
 * (u[i] - zero) * w[i], but call dot_u8 for the products, because that
 * is what the vector instructions can do. sum_w is the sum of all w[i],
 * which the library would store with the weights.
 *     make exercise CH=11 N=3
 * The starter forgets the zero point.
 */
#include <stddef.h>
#include <stdint.h>

int32_t dot_u8(const uint8_t *u, const int8_t *w, size_t n);
int32_t dot_with_zero(const uint8_t *u, int zero, const int8_t *w,
                      int32_t sum_w, size_t n);

int32_t dot_with_zero(const uint8_t *u, int zero, const int8_t *w,
                      int32_t sum_w, size_t n)
{
    (void)zero;
    (void)sum_w;
    return dot_u8(u, w, n);
}
