/* Test for exercise 6.3. */
#include <math.h>
#include <stdio.h>

double cycles_per_fma(int accumulators, int latency, int fma_per_cycle,
                      int loads_per_cycle);
int fewest_accumulators(int latency, int fma_per_cycle,
                        int loads_per_cycle);

int main(void)
{
    static const struct {
        int acc, latency, fma, loads;
        double cycles;
        int fewest;
    } x[] = {
        { 1, 4, 2, 2, 4.0, 4 },        { 2, 4, 2, 2, 2.0, 4 },
        { 4, 4, 2, 2, 1.0, 4 },        { 12, 4, 2, 2, 1.0, 4 },
        { 4, 4, 2, 3, 1.0, 6 },        { 8, 4, 4, 3, 2.0 / 3, 6 },
        { 2, 2, 2, 3, 1.0, 3 },        { 8, 2, 2, 3, 2.0 / 3, 3 },
        { 16, 5, 1, 4, 1.0, 5 },       { 3, 4, 2, 2, 4.0 / 3, 4 },
    };
    int failures = 0;
    for (size_t i = 0; i < sizeof x / sizeof x[0]; i++) {
        double c = cycles_per_fma(x[i].acc, x[i].latency, x[i].fma,
                                  x[i].loads);
        int f = fewest_accumulators(x[i].latency, x[i].fma, x[i].loads);
        if (!(fabs(c - x[i].cycles) <= 1e-12) || f != x[i].fewest) {
            printf("FAIL case %zu: %g cycles and %d, "
                   "expected %g and %d\n", i, c, f, x[i].cycles,
                   x[i].fewest);
            failures++;
        }
    }
    printf("exercise 6.3: %d failures\n", failures);
    return failures != 0;
}
