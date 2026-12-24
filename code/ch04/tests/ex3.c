/* Test for exercise 4.3. */
#include "lru.h"

size_t row_length(size_t cols, size_t rows, size_t size, size_t ways);

int main(void)
{
    static const size_t cols[] = { 1, 16, 100, 1000, 1024, 1536, 2048,
                                   4096 };
    static const size_t rows[] = { 4, 64, 100, 512 };
    static const size_t cache[][2] = { { 32768, 8 }, { 49152, 12 },
                                       { 1048576, 8 } };
    int failures = 0;
    for (size_t c = 0; c < sizeof cache / sizeof cache[0]; c++)
        for (size_t n = 0; n < sizeof cols / sizeof cols[0]; n++)
            for (size_t r = 0; r < sizeof rows / sizeof rows[0]; r++) {
                size_t size = cache[c][0], ways = cache[c][1];
                /* the answer, by trying every length */
                size_t want = (cols[n] + 15) / 16 * 16;
                while (lru_misses(rows[r], 4 * want, 2, size, ways)
                       != rows[r])
                    want += 16;
                size_t got = row_length(cols[n], rows[r], size, ways);
                if (got != want && failures++ < 5)
                    printf("FAIL %zu x %zu, %zu KiB, %zu ways: "
                           "%zu, expected %zu\n", rows[r], cols[n],
                           size / 1024, ways, got, want);
            }
    printf("exercise 4.3: %d failures\n", failures);
    return failures != 0;
}
