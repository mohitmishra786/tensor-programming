/* Test for exercise 13.1. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stddef.h>

size_t pick(const float *p, size_t n, float top, uint64_t *seed);

enum { N = 6, DRAWS = 100000 };

static int test(const float *p, float top, const double *share)
{
    int count[N + 1] = { 0 }, bad = 0;
    uint64_t seed = 42;
    for (int i = 0; i < DRAWS; i++) {
        size_t token = pick(p, N, top, &seed);
        count[token <= N ? token : N]++;
    }
    for (int i = 0; i < N; i++) {
        /* five standard deviations of a random count */
        double want = DRAWS * share[i];
        double room = 5.0 * sqrt(want * (1.0 - share[i]));
        if (fabs(count[i] - want) > room) {
            printf("FAIL top %.2f: token %d comes %d times, expected "
                   "about %.0f\n", (double)top, i, count[i], want);
            bad++;
        }
    }
    return bad;
}

int main(void)
{
    static const float p[N] = { 0.1f, 0.4f, 0.01f, 0.3f, 0.15f, 0.04f };
    int failures = 0;
    failures += test(p, 0.8f, (double[]){ 0, 0.4 / 0.85, 0, 0.3 / 0.85,
                                          0.15 / 0.85, 0 });
    failures += test(p, 0.3f, (double[]){ 0, 1, 0, 0, 0, 0 });
    failures += test(p, 1.0f, (double[]){ 0.1, 0.4, 0.01, 0.3, 0.15,
                                          0.04 });
    uint64_t a = 7, b = 7;
    for (int i = 0; i < 100; i++)
        if (pick(p, N, 0.9f, &a) != pick(p, N, 0.9f, &b)) {
            puts("FAIL the same seed gives another token");
            failures++;
            break;
        }
    printf("exercise 13.1: %d failures\n", failures);
    return failures != 0;
}
