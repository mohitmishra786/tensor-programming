/* Test for exercise 4.2: compare the formula with a simulated cache. */
#include "lru.h"

size_t walk_misses(size_t rows, size_t step, size_t rounds, size_t size,
                   size_t ways);

int main(void)
{
    static const size_t rows[] = { 1, 8, 9, 64, 100, 512, 513, 1000 };
    static const size_t step[] = { 64,   128,  1024, 4000 / 64 * 64,
                                   4096, 4160, 8192, 2112 };
    static const size_t cache[][2] = { /* bytes and ways */
        { 32768, 8 }, { 49152, 12 }, { 65536, 4 }, { 1048576, 8 },
    };
    int failures = 0;
    for (size_t c = 0; c < sizeof cache / sizeof cache[0]; c++)
        for (size_t s = 0; s < sizeof step / sizeof step[0]; s++)
            for (size_t r = 0; r < sizeof rows / sizeof rows[0]; r++) {
                size_t size = cache[c][0], ways = cache[c][1];
                size_t rounds = r == 0 ? 0 : 10; /* no walk at all */
                size_t want = lru_misses(rows[r], step[s], rounds, size,
                                         ways);
                size_t got = walk_misses(rows[r], step[s], rounds, size,
                                         ways);
                if (got != want && failures++ < 5)
                    printf("FAIL %zu rows, step %zu, %zu KiB, %zu ways: "
                           "%zu misses, expected %zu\n", rows[r],
                           step[s], size / 1024, ways, got, want);
            }
    printf("exercise 4.2: %d failures\n", failures);
    return failures != 0;
}
