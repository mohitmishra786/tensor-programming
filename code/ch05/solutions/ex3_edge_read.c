/* Solution 5.3.
 *
 * With n = 9 the second sliver has one column, and row[1] to row[7] are
 * not part of B. In the middle of the matrix they belong to the next
 * row, so the read is harmless and no tool complains. In the last row
 * they lie past the end of the buffer. Usually the allocator owns that
 * memory and nothing happens. When the buffer ends at the end of a
 * mapped page, the program is killed.
 *
 * The repair copies the full slivers with a constant count, which the
 * compiler turns into two vector moves, and treats the last sliver on
 * its own. The choice is made once per sliver.
 *
 * The common wrong answer allocates seven spare floats after B. That
 * hides the read for our own tensors. It does nothing for a view, or
 * for a matrix that belongs to the caller.
 */
#include "pack.h"

void pack_b_fast(float *dst, const float *b, ptrdiff_t rs, size_t k,
                 size_t n);

void pack_b_fast(float *dst, const float *b, ptrdiff_t rs, size_t k,
                 size_t n)
{
    size_t full = n / TN_NR * TN_NR, width = n - full;
    for (size_t j = 0; j < full; j += TN_NR)
        for (size_t p = 0; p < k; p++) {
            const float *row = b + (ptrdiff_t)p * rs + j;
            for (size_t x = 0; x < TN_NR; x++)
                dst[x] = row[x];
            dst += TN_NR;
        }
    if (width == 0)
        return;
    for (size_t p = 0; p < k; p++) {
        const float *row = b + (ptrdiff_t)p * rs + full;
        for (size_t x = 0; x < width; x++)
            dst[x] = row[x];
        for (size_t x = width; x < TN_NR; x++)
            dst[x] = 0.0f;
        dst += TN_NR;
    }
}
