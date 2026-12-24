/* Exercise 5.1. Choose kc from the shape of the L1 cache.
 *
 * A cache has `ways` places in each set, and size / ways bytes that map
 * to different sets. Return the largest kc for which
 *
 *   - one sliver of A, mr x kc floats, fills a whole number s of places
 *     in every set, with s at least 1,
 *   - one sliver of B, kc x nr floats, fits beside it, and
 *   - one place in every set stays free for the tile of C.
 *
 * Round kc down when mr does not divide evenly. Test it with
 *     make exercise CH=05 N=1
 * The version below gives the whole cache to B, and fails.
 */
#include <stddef.h>

size_t largest_kc(size_t l1_bytes, size_t ways, size_t mr, size_t nr);

size_t largest_kc(size_t l1_bytes, size_t ways, size_t mr, size_t nr)
{
    (void)ways;
    (void)mr;
    return l1_bytes / (nr * sizeof(float));
}
