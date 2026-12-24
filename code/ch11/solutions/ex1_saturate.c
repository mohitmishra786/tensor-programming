/* Solution 11.1.
 *
 * Two products of 255 * 127 are 64770 together, and 16 bits end at
 * 32767. So each of the 16 sums loses 32003, and all of them 512048.
 *
 * For the limit, both sides count. 2 * 255 * m <= 32767 gives m = 64,
 * and so does 32768 on the negative side. The weights then have 7 bits.
 *
 * The common wrong answer lets b change its sign from one element to
 * the next. The two products of a pair then cancel, and nothing
 * saturates.
 */
#include <stdint.h>

void wrong_input(uint8_t a[32], int8_t b[32]);
int safe_limit(void);

// ANCHOR: solution
void wrong_input(uint8_t a[32], int8_t b[32])
{
    for (int i = 0; i < 32; i++) {
        a[i] = 255;
        b[i] = 127;
    }
}

int safe_limit(void)
{
    return 32767 / (2 * 255);
}
// ANCHOR_END: solution
