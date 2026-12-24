/* Solution B.1.
 *
 * The product of the integers has fa + fb bits after the point. The
 * difference to fr says in which direction to go. When bits are left
 * over, we add half of the last bit that stays and shift to the right.
 * When bits are missing, we multiply, because a shift of a negative
 * number to the left is undefined in C. 15 more bits always fit into an
 * int64_t.
 *
 * The common wrong answer calculates 1 << (shift - 1) also for a shift
 * of 0. That is a shift by -1, which is undefined too.
 */
#include <stdint.h>

int16_t mul_formats(int16_t a, int fa, int16_t b, int fb, int fr);

// ANCHOR: solution
int16_t mul_formats(int16_t a, int fa, int16_t b, int fb, int fr)
{
    int shift = fa + fb - fr;
    int64_t p = (int64_t)a * b;
    if (shift > 0)
        p = (p + ((int64_t)1 << (shift - 1))) >> shift;
    else
        p *= (int64_t)1 << -shift;
    return p > INT16_MAX ? INT16_MAX
         : p < INT16_MIN ? INT16_MIN : (int16_t)p;
}
// ANCHOR_END: solution
