/* The number that has no opposite. */
#include "../maddubs.h"

#include <stdio.h>
#include <stdlib.h>

int main(void)
{
    static const int8_t pair[][2] = { { -1, 127 }, { -1, -127 },
                                      { -1, -128 }, { -100, -128 } };
    puts("   a     b  exact  with the sign of a moved to b");
    for (size_t i = 0; i < 4; i++) {
        int8_t a = pair[i][0], b = pair[i][1];
        uint8_t size = (uint8_t)abs(a);
        printf("%4d  %4d %6d  %d\n", a, b, a * b, size * sign(b, a));
    }
    return 0;
}
