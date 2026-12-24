/* Print a small matrix before and after packing. */
#include <stdio.h>

#include "pack.h"

int main(void)
{
    enum { K = 3, N = 10 };
    float b[K][N], packed[K * 2 * TN_NR];
    for (int p = 0; p < K; p++)
        for (int j = 0; j < N; j++)
            b[p][j] = (float)(100 * p + j);

    puts("B, 3 rows of 10:");
    for (int p = 0; p < K; p++) {
        for (int j = 0; j < N; j++)
            printf("%4.0f", b[p][j]);
        putchar('\n');
    }
    tn_pack_b(packed, &b[0][0], N, K, N, TN_NR);
    puts("\npacked, in memory order, 8 per line:");
    for (int i = 0; i < K * 2 * TN_NR; i++)
        printf("%4.0f%s", packed[i], i % TN_NR == TN_NR - 1 ? "\n" : "");
    return 0;
}
