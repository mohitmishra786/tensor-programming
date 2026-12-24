/* Exercise 5.3. Find the bug.
 *
 * This version of tn_pack_b always copies TN_NR floats, and then puts
 * zeros over the columns that B does not have. The packed buffer comes
 * out right for every shape, and every product built on it is right.
 * It is still wrong. Say why, find the first shape that shows it, and
 * repair it without a branch inside the inner loop.
 *     make exercise CH=05 N=3
 */
#include "pack.h"

void pack_b_fast(float *dst, const float *b, ptrdiff_t rs, size_t k,
                 size_t n);

void pack_b_fast(float *dst, const float *b, ptrdiff_t rs, size_t k,
                 size_t n)
{
    for (size_t j = 0; j < n; j += TN_NR) {
        size_t width = n - j < TN_NR ? n - j : TN_NR;
        for (size_t p = 0; p < k; p++) {
            const float *row = b + (ptrdiff_t)p * rs + j;
            for (size_t x = 0; x < TN_NR; x++)
                dst[x] = row[x];
            for (size_t x = width; x < TN_NR; x++)
                dst[x] = 0.0f;
            dst += TN_NR;
        }
    }
}
