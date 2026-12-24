/* A cache that throws out the line used least recently. */
#ifndef CH04_LRU_H
#define CH04_LRU_H

#include <stdio.h>
#include <string.h>

/* Misses of `rounds` walks over `rows` addresses, `step` bytes apart. */
static inline size_t lru_misses(size_t rows, size_t step, size_t rounds,
                                size_t size, size_t ways)
{
    enum { LINE = 64, MOST_SETS = 2048, MOST_WAYS = 16 };
    static size_t line[MOST_SETS][MOST_WAYS]; /* newest first, 0 empty */
    memset(line, 0, sizeof line);
    size_t sets = size / (ways * LINE), misses = 0;
    for (size_t r = 0; r < rounds; r++)
        for (size_t i = 0; i < rows; i++) {
            size_t tag = i * step / LINE + 1;
            size_t *way = line[(tag - 1) % sets], w = 0;
            while (w < ways - 1 && way[w] != tag)
                w++;
            misses += way[w] != tag;
            memmove(way + 1, way, w * sizeof *way);
            way[0] = tag;
        }
    return misses;
}

#endif
