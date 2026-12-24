/* Solution 4.2.
 *
 * Each set is a small cache of its own. If at most `ways` of the lines
 * belong to a set, they all stay, and only the first round misses. With
 * one line more, the set always throws out the line that comes next, and
 * every access to it misses.
 *
 * So one more row can turn 8 misses into 9 * rounds. The common wrong
 * answer counts only the lines that do not fit, one per round. A cache
 * that throws out the oldest line does worse than that.
 */
#include <stddef.h>

size_t walk_misses(size_t rows, size_t step, size_t rounds, size_t size,
                   size_t ways);

size_t walk_misses(size_t rows, size_t step, size_t rounds, size_t size,
                   size_t ways)
{
    size_t sets = size / (64 * ways), misses = 0;
    for (size_t i = 0; i < rows; i++) {
        size_t sharing = 0; /* lines in the set of row i */
        for (size_t other = 0; other < rows; other++)
            sharing += other * step / 64 % sets == i * step / 64 % sets;
        misses += sharing <= ways && rounds > 0 ? 1 : rounds;
    }
    return misses;
}
