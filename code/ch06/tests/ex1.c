/* Test for exercise 6.1. */
#include "../guard.h"
#include "check.h"

float tn_max(const float *x, size_t n);

int main(void)
{
    enum { MOST = 100 };
    float *end = guarded_end(MOST);
    int failures = 0;
    for (int sign = -1; sign <= 1; sign += 2)
        for (size_t n = 1; n <= MOST; n++)
            for (size_t at = 0; at < n; at++) {
                float *x = end - n;
                for (size_t i = 0; i < n; i++)
                    x[i] = (float)sign * 10.0f - (float)i / 100.0f;
                x[at] = (float)sign * 10.0f + 1.0f;
                float got = tn_max(x, n);
                if (got != x[at] && failures++ < 5)
                    printf("FAIL n=%zu, largest at %zu: %g, "
                           "expected %g\n", n, at, got, x[at]);
            }
    printf("exercise 6.1: %d failures\n", failures);
    return failures != 0;
}
