/* Solution 5.2.
 *
 * Packing visits element (p, j) of B in a fixed order and writes the
 * results one after another. Where the element lives is the business of
 * the strides: b[p * rs + j * cs]. The order of the visits, and so the
 * layout of dst, does not change. The kernel never learns that B was
 * transposed.
 *
 * The common wrong answer swaps the two loops as well as the strides.
 * That packs the transpose of the matrix that was asked for. With a
 * square B every size still fits, so only a test of the values finds it.
 */
#include "pack.h"

void pack_b_strided(float *dst, const float *b, ptrdiff_t rs,
                    ptrdiff_t cs, size_t k, size_t n);

void pack_b_strided(float *dst, const float *b, ptrdiff_t rs,
                    ptrdiff_t cs, size_t k, size_t n)
{
    for (size_t j = 0; j < n; j += TN_NR) {
        size_t width = n - j < TN_NR ? n - j : TN_NR;
        for (size_t p = 0; p < k; p++) {
            const float *row = b + (ptrdiff_t)p * rs + (ptrdiff_t)j * cs;
            for (size_t x = 0; x < width; x++)
                *dst++ = row[(ptrdiff_t)x * cs];
            for (size_t x = width; x < TN_NR; x++)
                *dst++ = 0.0f;
        }
    }
}
