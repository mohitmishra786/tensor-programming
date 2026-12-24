/* Test for exercise 8.2. The numbers are round ones, not measurements. */
#include <stdio.h>

int best_threads(double multiply_adds, double ns, const double *region,
                 int most);

int main(void)
{
    static const double region[] = { 0, 0, 1000, 1500, 4000 };
    static const struct {
        double work;
        int most, want;
    } cases[] = {
        { 1e3, 4, 1 },  /* 100 ns of work */
        { 2e4, 4, 1 },  /* 2000 ns: 2 threads take 2000 ns as well */
        { 3e4, 4, 2 },  /* 3000 ns: 2500 with 2, 2500 with 3 */
        { 1e5, 4, 3 },  /* 10000 ns: 4833 with 3, 6500 with 4 */
        { 1e6, 4, 4 },  /* 100 us */
        { 1e6, 3, 3 },  /* no more than there are */
        { 1e6, 1, 1 },
    };
    int failures = 0;
    for (unsigned i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        int t = best_threads(cases[i].work, 0.1, region, cases[i].most);
        if (t != cases[i].want) {
            printf("FAIL %.0f multiply-adds, at most %d threads: %d, "
                   "not %d\n", cases[i].work, cases[i].most, t,
                   cases[i].want);
            failures++;
        }
    }
    printf("exercise 8.2: %d failures\n", failures);
    return failures != 0;
}
