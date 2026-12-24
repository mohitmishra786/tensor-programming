/* Solution 4.3.
 *
 * Rows that are `lines` cache lines apart come back to the same set
 * after sets / gcd(lines, sets) steps. So the column uses that many
 * sets, and each of them holds `ways` lines. The number of sets is
 * usually a power of two, so an odd number of lines uses all of them.
 *
 * The common wrong answer adds one line whenever the length is a power
 * of two. That misses lengths such as 1536, and it wastes memory when
 * the column is short enough anyway.
 */
#include <stddef.h>

size_t row_length(size_t cols, size_t rows, size_t size, size_t ways);

static size_t gcd(size_t a, size_t b)
{
    return b == 0 ? a : gcd(b, a % b);
}

size_t row_length(size_t cols, size_t rows, size_t size, size_t ways)
{
    size_t sets = size / (64 * ways);
    size_t lines = (cols + 15) / 16;
    while (rows > ways * (sets / gcd(lines, sets)))
        lines++;
    return lines * 16;
}
