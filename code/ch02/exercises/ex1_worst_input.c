/* Exercise 2.1. Fill x so that adding it up from first to last in float
 * gives a result with no correct digit.
 *
 * The exact sum must not be zero, and the error of the float sum must be
 * at least as large as the exact sum. All elements must be finite, and
 * n is at least 3.
 *     make exercise CH=02 N=1
 * The version below gives an exact sum, and fails.
 */
#include <stddef.h>

void worst_input(float *x, size_t n);

void worst_input(float *x, size_t n)
{
    for (size_t i = 0; i < n; i++)
        x[i] = 1.0f;
}
