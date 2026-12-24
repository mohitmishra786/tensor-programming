/* Solution 2.1.
 *
 * Start with 2^24. The next float is 2 away, so adding 1 gives exactly
 * half of that distance, and the tie goes to the even neighbour, which
 * is 2^24 itself. Every 1 is lost. At the end, take 2^24 away again. The
 * float sum is 0, the exact sum is n - 2, and the error is 100%.
 *
 * Every single operation was as exact as it can be. The last subtraction
 * makes no error at all: it only removes the large part and leaves what
 * the earlier additions got wrong.
 *
 * The common wrong answer adds numbers of very different sizes and no
 * cancellation, such as 2^24 followed by ones. The float sum is then off
 * by n - 1, but the exact sum is over 2^24, so most digits are right.
 */
#include <stddef.h>

void worst_input(float *x, size_t n);

void worst_input(float *x, size_t n)
{
    x[0] = 16777216.0f;
    for (size_t i = 1; i + 1 < n; i++)
        x[i] = 1.0f;
    x[n - 1] = -16777216.0f;
}
