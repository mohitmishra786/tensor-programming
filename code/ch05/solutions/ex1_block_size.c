/* Solution 5.1.
 *
 * Let way = size / ways, the bytes of one place in every set. A sliver
 * of A that fills s places has mr * kc * 4 = s * way bytes, so
 * kc = s * way / (4 * mr). The sliver of B has nr / mr times as many
 * bytes and needs s * nr / mr places. Both must fit in ways - 1:
 *
 *     s + s * nr / mr <= ways - 1
 *     s               <= (ways - 1) * mr / (mr + nr)
 *
 * This is the model of Low et al., "Analytical Modeling Is Enough for
 * High-Performance BLIS", section 4.3.4. Whole places matter because
 * then each new sliver of A lands on the previous one and evicts that,
 * and not the sliver of B, which is needed again.
 *
 * The common wrong answer divides the capacity, as in
 * size / 2 / (4 * nr). It agrees on a 32 KiB 8-way cache with a 4 x 8
 * tile and is wrong on the others, because it ignores the ways.
 *
 * The curve. Every kernel call loads and stores one tile of C and has a
 * fixed cost to start. With a small kc there are few multiply-adds to
 * share that cost, so the time falls like 1 / kc and then levels off.
 * Past the L1 size the sliver of B comes from L2. On most of our
 * machines the prefetcher keeps up and the curve stays flat. The
 * i7-8700B has only 256 KiB of L2. At kc = 8200 the sliver of B is that
 * large, nothing else fits beside it, and the time goes up by a third.
 */
#include <stddef.h>

size_t largest_kc(size_t l1_bytes, size_t ways, size_t mr, size_t nr);

size_t largest_kc(size_t l1_bytes, size_t ways, size_t mr, size_t nr)
{
    size_t way = l1_bytes / ways;
    size_t s = (ways - 1) * mr / (mr + nr);
    return s * way / (mr * sizeof(float));
}
