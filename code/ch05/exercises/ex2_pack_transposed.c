/* Exercise 5.2. Pack a transposed B without transposing it first.
 *
 * tn_pack_b assumes that neighbours in a row are adjacent. Here the
 * step from column to column is cs elements, and the step from row to
 * row is rs. A transposed view has rs = 1 and cs = the old row stride.
 * Fill dst exactly as tn_pack_b would for the same k x n values: slivers
 * of TN_NR columns, row by row, with zeros after the last column.
 *     make exercise CH=05 N=2
 * The version below ignores cs, and fails.
 */
#include "pack.h"

void pack_b_strided(float *dst, const float *b, ptrdiff_t rs,
                    ptrdiff_t cs, size_t k, size_t n);

void pack_b_strided(float *dst, const float *b, ptrdiff_t rs,
                    ptrdiff_t cs, size_t k, size_t n)
{
    (void)cs;
    tn_pack_b(dst, b, rs, k, n, TN_NR);
}
