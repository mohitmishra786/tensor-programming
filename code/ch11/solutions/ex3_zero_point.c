/* Solution 11.3.
 *
 * The sum of (u - zero) * w is the sum of u * w minus zero times the
 * sum of w. The second part does not depend on u, so the kernel stays as
 * it is, and the correction costs one multiplication for each result.
 *
 * The common wrong answer subtracts zero from every u first. The
 * difference lies between -255 and 255 and no longer fits in a byte.
 */
#include <stddef.h>
#include <stdint.h>

int32_t dot_u8(const uint8_t *u, const int8_t *w, size_t n);
int32_t dot_with_zero(const uint8_t *u, int zero, const int8_t *w,
                      int32_t sum_w, size_t n);

// ANCHOR: solution
int32_t dot_with_zero(const uint8_t *u, int zero, const int8_t *w,
                      int32_t sum_w, size_t n)
{
    return dot_u8(u, w, n) - zero * sum_w;
}
// ANCHOR_END: solution
