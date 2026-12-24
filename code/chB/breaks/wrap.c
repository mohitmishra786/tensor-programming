/* 200 * 200 in Q16.16, where the largest number is just below 32768 */
#include <stdio.h>

#include "../fixed.h"

int main(void)
{
    q16 a = 200 * 65536;
    q16 cut = (q16)(((int64_t)a * a) >> 16);
    printf("cut to 32 bits  %14.5f\n", cut / 65536.0);
    printf("saturated       %14.5f\n", q16_mul(a, a) / 65536.0);
    return 0;
}
