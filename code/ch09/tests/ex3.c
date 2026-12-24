/* Test for exercise 9.3. */
#include <math.h>
#include <stdio.h>

double copies(size_t m, size_t k, size_t n);

int main(void)
{
    static const struct {
        size_t m, k, n;
        double want;
    } cases[] = {
        { 1, 768, 768, 769.0 / 768.0 }, { 768, 1, 1, 769.0 / 768.0 },
        { 960, 960, 960, 1.0 / 480.0 }, { 8, 768, 768, 97.0 / 768.0 },
        { 2, 3, 4, 0.75 },              { 1, 1, 1, 2.0 },
        { 0, 5, 5, 0.0 },               { 5, 0, 5, 0.0 },
        { 5, 5, 0, 0.0 },
    };
    int failures = 0;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        double got = copies(cases[i].m, cases[i].k, cases[i].n);
        if (!(fabs(got - cases[i].want) < 1e-12)) {
            printf("FAIL %zu x %zu x %zu: %.6f, not %.6f\n", cases[i].m,
                   cases[i].k, cases[i].n, got, cases[i].want);
            failures++;
        }
    }
    printf("exercise 9.3: %d failures\n", failures);
    return failures != 0;
}
