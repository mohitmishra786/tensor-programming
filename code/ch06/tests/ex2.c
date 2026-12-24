/* Test for exercise 6.2. */
#include "../guard.h"
#include "../lanes.h"
#include "check.h"

float dot_tail(const float *x, const float *y, size_t n);

int main(void)
{
    float *end_x = guarded_end(LANES), *end_y = guarded_end(LANES);
    int failures = 0;
    for (size_t n = 0; n < LANES; n++) {
        float *x = end_x - n, *y = end_y - n, want = 0.0f;
        for (size_t i = 0; i < n; i++) {
            x[i] = (float)(i + 1);
            y[i] = (float)(10 * i + 3);
            want += x[i] * y[i]; /* small integers, so this is exact */
        }
        float got = dot_tail(x, y, n);
        if (got != want) {
            printf("FAIL n=%zu: %g, expected %g\n", n, got, want);
            failures++;
        }
    }
    printf("exercise 6.2: %d failures\n", failures);
    return failures != 0;
}
