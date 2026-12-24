/* Test for exercise 3.2. */
#include <math.h>
#include <stdio.h>

double peak_gflops(double ghz, int fma_units, int lanes);
int chains_needed(int latency, int fma_units);

int main(void)
{
    static const struct {
        double ghz;
        int units, lanes, latency, chains;
        double gflops;
    } cpu[] = {
        { 3.0, 2, 8, 4, 8, 96.0 },   /* two units of 256 bits */
        { 3.2, 4, 4, 4, 16, 102.4 }, /* four units of 128 bits */
        { 3.4, 2, 4, 4, 8, 54.4 },   /* two units of 128 bits */
        { 2.5, 1, 16, 5, 5, 80.0 },  /* one unit of 512 bits */
    };
    int failures = 0;
    for (size_t i = 0; i < sizeof cpu / sizeof cpu[0]; i++) {
        double p = peak_gflops(cpu[i].ghz, cpu[i].units, cpu[i].lanes);
        int n = chains_needed(cpu[i].latency, cpu[i].units);
        if (!(fabs(p - cpu[i].gflops) <= 1e-9) || n != cpu[i].chains) {
            printf("FAIL case %zu: %g and %d, expected %g and %d\n", i,
                   p, n, cpu[i].gflops, cpu[i].chains);
            failures++;
        }
    }
    printf("exercise 3.2: %d failures\n", failures);
    return failures != 0;
}
