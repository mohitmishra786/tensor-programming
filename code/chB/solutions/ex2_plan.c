/* Solution B.2.
 *
 * The arrays get their places in the order of size, the largest one
 * first. For each one we look for the lowest offset that is free. We
 * start at 0. If an array that is needed at the same time is in the
 * way, we move behind it and look again. A small array often fits into a gap
 * that the large ones have left. The plan is not always the best one,
 * because finding that takes very long for many arrays.
 *
 * The common wrong answer compares only with the array before. Then an
 * array can land on another one that is still needed.
 */
#include <stdbool.h>
#include <stddef.h>

size_t plan(size_t n, const size_t *size, const int *first,
            const int *last, size_t *offset);

// ANCHOR: solution
size_t plan(size_t n, const size_t *size, const int *first,
            const int *last, size_t *offset)
{
    bool placed[32] = { false };
    size_t total = 0;
    for (size_t round = 0; round < n; round++) {
        size_t i = n;
        for (size_t j = 0; j < n; j++) /* the largest one left */
            if (!placed[j] && (i == n || size[j] > size[i]))
                i = j;
        size_t at = 0;
        for (size_t j = 0; j < n; j++)
            if (placed[j] && first[i] <= last[j] && first[j] <= last[i]
                && at < offset[j] + size[j]
                && offset[j] < at + size[i]) {
                at = offset[j] + size[j];
                j = (size_t)-1; /* look at all of them again */
            }
        offset[i] = at;
        placed[i] = true;
        if (at + size[i] > total)
            total = at + size[i];
    }
    return total;
}
// ANCHOR_END: solution
