/* Exercise 1.3. Find the overflow.
 *
 * matrix_bytes should compute the bytes of a rows x cols matrix of
 * floats, and return 0 if the number does not fit in size_t. The author
 * knew that the product can wrap around, and added a check. Find a shape
 * that gets past the check with a wrong answer. Then repair the check.
 *     make exercise CH=01 N=3
 */
#include <stddef.h>

int matrix_bytes(size_t rows, size_t cols, size_t *bytes);

int matrix_bytes(size_t rows, size_t cols, size_t *bytes)
{
    size_t total = rows * cols * sizeof(float);
    if (total < rows || total < cols)
        return 0; /* it wrapped around */
    *bytes = total;
    return 1;
}
