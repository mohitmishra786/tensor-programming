/* Solution 9.3.
 *
 * Packing copies m * k + k * n floats, and the product has m * k * n
 * multiply-adds. The quotient is 1/n + 1/m. The depth k cancels.
 *
 * For n = 960 that is one copy for 480 multiply-adds. For a single row
 * it is more than one copy for each. The FMA units do 16 multiply-adds
 * per instruction or 8, and then wait for the copies.
 *
 * The common wrong answer looks at the size of the product alone. An
 * 84 x 84 x 84 product has as many multiply-adds as 1 x 768 x 768, and
 * copies 42 times less.
 */
#include <stddef.h>

double copies(size_t m, size_t k, size_t n);

// ANCHOR: copies
double copies(size_t m, size_t k, size_t n)
{
    if (m == 0 || k == 0 || n == 0)
        return 0.0;
    return 1.0 / (double)n + 1.0 / (double)m;
}
// ANCHOR_END: copies
