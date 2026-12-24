/* Test for exercise 4.1. */
#include "check.h"

double lines_per_step(char loop, const tn_tensor *c, const tn_tensor *a,
                      const tn_tensor *b);
char best_inner_loop(const tn_tensor *c, const tn_tensor *a,
                     const tn_tensor *b);

int main(void)
{
    enum { N = 200, SMALL = 8 };
    tn_tensor r, t, s; /* by rows, by columns, by rows of 8 floats */
    MUST(tn_create(&r, TN_F32, 2, (size_t[]){ N, N }));
    MUST(tn_transpose(&t, &r, 0, 1));
    MUST(tn_create(&s, TN_F32, 2, (size_t[]){ SMALL, SMALL }));
    const struct {
        const char *name;
        const tn_tensor *c, *a, *b;
        double i, j, p; /* cache lines per step of each loop */
        char best;
    } x[] = {
        { "all by rows", &r, &r, &r, 2, 0.125, 1.0625, 'j' },
        { "all by columns", &t, &t, &t, 0.125, 2, 1.0625, 'i' },
        { "B by columns", &r, &r, &t, 2, 1.0625, 0.125, 'p' },
        { "8 x 8, by rows", &s, &s, &s, 1, 0.125, 0.5625, 'j' },
    };
    int failures = 0;
    for (size_t k = 0; k < sizeof x / sizeof x[0]; k++) {
        double i = lines_per_step('i', x[k].c, x[k].a, x[k].b);
        double j = lines_per_step('j', x[k].c, x[k].a, x[k].b);
        double p = lines_per_step('p', x[k].c, x[k].a, x[k].b);
        char best = best_inner_loop(x[k].c, x[k].a, x[k].b);
        if (i != x[k].i || j != x[k].j || p != x[k].p
            || best != x[k].best) {
            printf("FAIL %s: i %g, j %g, p %g, best %c\n", x[k].name, i,
                   j, p, best);
            printf("     expected i %g, j %g, p %g, best %c\n", x[k].i,
                   x[k].j, x[k].p, x[k].best);
            failures++;
        }
    }
    tn_free(&r);
    tn_free(&s);
    printf("exercise 4.1: %d failures\n", failures);
    return failures != 0;
}
