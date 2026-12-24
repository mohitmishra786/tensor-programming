/* Exercise B.2. A plan for the memory.
 *
 * Array i has size[i] bytes, a multiple of 8. It is written in step
 * first[i] and read for the last time in step last[i]. Give each array
 * an offset, a multiple of 8. Two arrays that are needed in the same
 * step must not overlap, and all others may. Return the size of the
 * memory that this plan needs. There are at most 32 arrays.
 *     make exercise CH=B N=2
 * The starter gives every array its own place.
 */
#include <stddef.h>

size_t plan(size_t n, const size_t *size, const int *first,
            const int *last, size_t *offset);

size_t plan(size_t n, const size_t *size, const int *first,
            const int *last, size_t *offset)
{
    size_t total = 0;
    (void)first;
    (void)last;
    for (size_t i = 0; i < n; i++) {
        offset[i] = total;
        total += size[i];
    }
    return total;
}
