/* One rounding against two. */
#include <math.h>
#include <stdio.h>

int main(void)
{
    // ANCHOR: fused
    volatile float x = 0.1f; /* computed when the program runs */
    float square = x * x;                 /* rounded */
    float plain = x * x - square;         /* rounded in the same way */
    float fused = fmaf(x, x, -square);    /* the exact x * x */
    // ANCHOR_END: fused
    printf("x * x           %.9g\n", square);
    printf("x * x - square  %g\n", plain);
    printf("the same, fused %g\n", fused);
    return 0;
}
