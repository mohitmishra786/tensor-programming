/* Solution A.2.
 *
 * Column q of A and row q of B belong together, for q from 0 to 63. Row
 * q of B is in row q / 4 of the tile. There, the group for column j
 * starts at byte 4 j, and q % 4 is the place in the group.
 *
 * The common wrong answer mixes up the two parts of q, with b[q % 4]
 * and 4 * j + q / 4. Then only four rows of the tile are used.
 */
#include <stdint.h>

void tile_dp(int32_t c[16][16], const int8_t a[16][64],
             const int8_t b[16][64]);

// ANCHOR: solution
void tile_dp(int32_t c[16][16], const int8_t a[16][64],
             const int8_t b[16][64])
{
    for (int i = 0; i < 16; i++)
        for (int j = 0; j < 16; j++)
            for (int q = 0; q < 64; q++)
                c[i][j] += a[i][q] * b[q / 4][4 * j + q % 4];
}
// ANCHOR_END: solution
