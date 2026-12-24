/* This program must not link: the array is larger than the memory. */
#include "board.h"

static float h[300][32]; /* all points at once, as in appendix C */

int main(void)
{
    for (int i = 0; i < 300; i++)
        h[i][i % 32] = 1.0f;
    put_number((uint32_t)h[1][1]);
    return 0;
}
