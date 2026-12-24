/* Test for exercise 7.1. */
#include <math.h>
#include <stdio.h>

int registers(int mr, int v);
double fraction(int mr, int v, int available, int latency,
                int fma_per_cycle, int loads_per_cycle);

int main(void)
{
    static const struct {
        int mr, v, available, latency, fma, loads, registers;
        double fraction;
    } x[] = {
        { 6, 2, 16, 4, 2, 2, 15, 1.0 },
        { 4, 2, 16, 4, 2, 2, 11, 1.0 },
        { 8, 1, 16, 4, 2, 2, 10, 8.0 / 9 },
        { 12, 1, 16, 4, 2, 2, 14, 12.0 / 13 },
        { 4, 1, 16, 4, 2, 2, 6, 0.5 },
        { 4, 3, 16, 4, 2, 2, 16, 1.0 },
        { 7, 2, 16, 4, 2, 2, 17, 0.0 },
        { 8, 3, 32, 4, 4, 3, 28, 1.0 },
        { 4, 2, 32, 4, 4, 3, 11, 0.5 },
        { 10, 3, 32, 4, 4, 3, 34, 0.0 },
        { 1, 1, 16, 4, 2, 2, 3, 0.125 },
    };
    int failures = 0;
    for (size_t i = 0; i < sizeof x / sizeof x[0]; i++) {
        int r = registers(x[i].mr, x[i].v);
        double f = fraction(x[i].mr, x[i].v, x[i].available,
                            x[i].latency, x[i].fma, x[i].loads);
        if (r != x[i].registers || !(fabs(f - x[i].fraction) <= 1e-12)) {
            printf("FAIL %d x %d: %d registers and %.3f, "
                   "expected %d and %.3f\n", x[i].mr, x[i].v, r, f,
                   x[i].registers, x[i].fraction);
            failures++;
        }
    }
    printf("exercise 7.1: %d failures\n", failures);
    return failures != 0;
}
