/* The distance from a float to the next larger one. */
#include <math.h>
#include <stdio.h>

int main(void)
{
    static const float x[] = { 1.0f, 2.0f, 1000.0f, 1e6f, 16777216.0f };
    puts("       x      next float - x");
    for (size_t i = 0; i < sizeof x / sizeof x[0]; i++)
        printf("%8.0f      %.9g\n", x[i],
               nextafterf(x[i], INFINITY) - x[i]);
    // ANCHOR: stuck
    volatile float big = 16777216.0f; /* 2^24 */
    float more = big + 1.0f;
    // ANCHOR_END: stuck
    printf("\n16777216 + 1 = %.0f\n", more);
    return 0;
}
