/* Exercise A.2. The tile instruction in plain C.
 *
 * a is a tile with 16 rows of 64 bytes, from 64 columns of A. b comes
 * from amx_group: row p of the tile has rows 4 p to 4 p + 3 of B, in
 * groups of four bytes from the same column. Add their product to c,
 * which has 16 x 16 int32, like _tile_dpbssd.
 *     make exercise CH=A N=2
 * The starter reads b as if it were a normal matrix.
 */
#include <stdint.h>

void tile_dp(int32_t c[16][16], const int8_t a[16][64],
             const int8_t b[16][64]);

void tile_dp(int32_t c[16][16], const int8_t a[16][64],
             const int8_t b[16][64])
{
    for (int i = 0; i < 16; i++)
        for (int j = 0; j < 16; j++)
            for (int p = 0; p < 16; p++)
                c[i][j] += a[i][p] * b[p][j];
}
