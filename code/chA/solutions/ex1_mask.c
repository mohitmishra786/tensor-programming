/* Solution A.1.
 *
 * There are three cases: nothing is left, less than a vector is left,
 * or enough is left. The first test has to come before the subtraction,
 * because n - from is a size_t and becomes huge below 0.
 *
 * The common wrong answer is (1 << left) - 1 without a test. For 32
 * and more, this shift is undefined in C. On x86 it shifts by
 * left % 32, so the mask for 32 floats is 0, and they are ignored.
 */
#include <stddef.h>
#include <stdint.h>

uint16_t row_mask(size_t n, size_t from);

// ANCHOR: solution
uint16_t row_mask(size_t n, size_t from)
{
    if (from >= n)
        return 0;
    size_t left = n - from;
    return left >= 16 ? 0xffff : (uint16_t)((1u << left) - 1);
}
// ANCHOR_END: solution
