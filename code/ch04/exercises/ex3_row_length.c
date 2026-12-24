/* Exercise 4.3. A row length that is kind to the cache.
 *
 * A matrix of floats has `rows` rows and `cols` columns. Return the
 * smallest distance between rows, in floats, for which
 *   - it is at least cols and a multiple of 16, one cache line, and
 *   - a whole column fits into the cache of `size` bytes and `ways`
 *     ways, so that no set gets more than `ways` lines.
 * The caller makes sure that rows * 64 <= size, so there is an answer.
 *     make exercise CH=04 N=3
 * The starter forgets the second condition.
 */
#include <stddef.h>

size_t row_length(size_t cols, size_t rows, size_t size, size_t ways);

size_t row_length(size_t cols, size_t rows, size_t size, size_t ways)
{
    (void)rows, (void)size, (void)ways;
    return (cols + 15) / 16 * 16;
}
