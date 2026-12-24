/* Solution 1.3.
 *
 * With rows = 2^33 and cols = 2^30 + 1 the true size is
 * 2^65 + 2^35 bytes. Modulo 2^64 that is 2^35, which is larger than both
 * factors, so the check passes and the matrix gets 32 GiB in place of
 * 32 EiB. A wrapped sum is always smaller than its parts. A wrapped
 * product can be anything.
 *
 * So the question has to be asked before the multiplication:
 * rows * cols fits exactly when rows <= SIZE_MAX / cols. The second
 * multiplication, by sizeof(float), needs the same question.
 *
 * The common wrong answer checks only rows * cols and forgets the
 * factor 4. SIZE_MAX / 4 + 2 rows of 1 column then wrap to 4 bytes.
 */
#include <stddef.h>
#include <stdint.h>

int matrix_bytes(size_t rows, size_t cols, size_t *bytes);

int matrix_bytes(size_t rows, size_t cols, size_t *bytes)
{
    if (cols != 0 && rows > SIZE_MAX / cols)
        return 0;
    size_t count = rows * cols;
    if (count > SIZE_MAX / sizeof(float))
        return 0;
    *bytes = count * sizeof(float);
    return 1;
}
