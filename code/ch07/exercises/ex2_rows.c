/* Exercise 7.2. A kernel for the leftover rows.
 *
 * Add the product of the slivers a and b to the first m rows of a tile
 * of C, 1 <= m <= MR. The sliver of A is packed as usual, so there are
 * MR floats for every p, and the floats from m on do not count. Do not
 * touch the other rows of C, and do no work for them.
 *     make exercise CH=07 N=2
 * The starter runs the full kernel, and that writes into rows that are
 * not ours. tn_kernel_edge would get the right result in the time of a
 * full tile.
 */
#include "../../ch06/lanes.h"
#include "pack.h"

/* the shape of the tile: MR rows of V vectors */
#if defined(__x86_64__)
enum { MR = 6, V = 2 };
#else
enum { MR = 8, V = 3 };
#endif

void kernel_rows(size_t m, size_t k, const float *a, const float *b,
                 float *c, ptrdiff_t rs);

void kernel_rows(size_t m, size_t k, const float *a, const float *b,
                 float *c, ptrdiff_t rs)
{
    (void)m;
    tn_current_kernel()->run(k, a, b, c, rs);
}
