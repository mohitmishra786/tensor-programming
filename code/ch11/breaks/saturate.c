/* Two products that do not fit into 16 bits together. */
#include "../maddubs.h"

#include <stdio.h>

int main(void)
{
    static const struct {
        uint8_t a[2];
        int8_t b[2];
    } pair[] = { { { 100, 100 }, { 100, 100 } },
                 { { 127, 127 }, { 127, 127 } },
                 { { 255, 255 }, { 64, 64 } },
                 { { 255, 255 }, { 127, 127 } },
                 { { 255, 255 }, { -127, -127 } } };
    puts("  a          b             exact  maddubs");
    for (size_t i = 0; i < sizeof pair / sizeof pair[0]; i++) {
        const uint8_t *a = pair[i].a;
        const int8_t *b = pair[i].b;
        printf("%3d %3d   %4d %4d   %8d %8d\n", a[0], a[1], b[0], b[1],
               a[0] * b[0] + a[1] * b[1], maddubs(a, b));
    }
    return 0;
}
