/* Exercise 4.2. Explain a miss count.
 *
 * A loop reads `rows` elements that are `step` bytes apart, and then
 * the same elements again, `rounds` times in all. step is a multiple of
 * 64, so every element lies in another cache line. The cache has `size`
 * bytes, `ways` ways and lines of 64 bytes, and it is empty at first. A
 * full set throws out the line that was used least recently.
 *
 * Return the number of misses.
 *     make exercise CH=04 N=2
 * The starter asks only whether all lines fit into the cache.
 */
#include <stddef.h>

size_t walk_misses(size_t rows, size_t step, size_t rounds, size_t size,
                   size_t ways);

size_t walk_misses(size_t rows, size_t step, size_t rounds, size_t size,
                   size_t ways)
{
    (void)step, (void)ways;
    if (rows * 64 <= size)
        return rows;
    return rows * rounds;
}
