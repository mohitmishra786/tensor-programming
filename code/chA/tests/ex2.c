/* Test for exercise A.2: a product of 16 x 64 and 64 x 16 */
#include <stdint.h>
#include <stdio.h>

void tile_dp(int32_t c[16][16], const int8_t a[16][64],
             const int8_t b[16][64]);

int main(void)
{
    static int8_t a[16][64], b[64][16], grouped[16][64];
    static int32_t c[16][16];
    uint32_t r = 1;
    for (int q = 0; q < 64; q++)
        for (int i = 0; i < 16; i++) {
            r = r * 1664525u + 1013904223u;
            a[i][q] = (int8_t)(r >> 24);
            b[q][i] = (int8_t)(r >> 16);
            grouped[q / 4][4 * i + q % 4] = b[q][i];
            c[i][q % 16] = i;
        }
    tile_dp(c, (const int8_t (*)[64])a, (const int8_t (*)[64])grouped);
    for (int i = 0; i < 16; i++)
        for (int j = 0; j < 16; j++) {
            int32_t want = i;
            for (int q = 0; q < 64; q++)
                want += a[i][q] * b[q][j];
            if (c[i][j] != want) {
                printf("FAIL c[%d][%d] is %d, expected %d\n", i, j,
                       c[i][j], want);
                return 1;
            }
        }
    puts("exercise A.2 passed");
    return 0;
}
