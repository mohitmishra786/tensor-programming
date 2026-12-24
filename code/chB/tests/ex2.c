/* Test for exercise B.2 */
#include "check.h"

enum { MOST = 32 };

size_t plan(size_t n, const size_t *size, const int *first,
            const int *last, size_t *offset);

/* Stops if two arrays share a byte in the same step. Returns the
   size. */
static size_t try_plan(size_t n, const size_t *size, const int *first,
                       const int *last)
{
    size_t offset[MOST] = { 0 }, end = 0;
    size_t total = plan(n, size, first, last, offset);
    for (size_t i = 0; i < n; i++) {
        end = offset[i] + size[i] > end ? offset[i] + size[i] : end;
        if (offset[i] % 8 != 0) {
            printf("FAIL offset %zu is not a multiple of 8\n",
                   offset[i]);
            exit(1);
        }
        for (size_t j = 0; j < i; j++)
            if (first[i] <= last[j] && first[j] <= last[i]
                && offset[i] < offset[j] + size[j]
                && offset[j] < offset[i] + size[i]) {
                printf("FAIL arrays %zu and %zu overlap\n", j, i);
                exit(1);
            }
    }
    if (total != end) {
        printf("FAIL plan returns %zu, but the arrays end at %zu\n",
               total, end);
        exit(1);
    }
    return total;
}

static void expect(size_t got, size_t want, const char *what)
{
    if (got > want) {
        printf("FAIL %s needs %zu bytes, but %zu are enough\n", what,
               got, want);
        exit(1);
    }
}

int main(void)
{
    /* x, z, h, y and p of a network, each needed for two steps */
    expect(try_plan(5, (size_t[]){ 16, 256, 128, 16, 16 },
                    (int[]){ 0, 1, 2, 3, 4 },
                    (int[]){ 1, 2, 3, 4, 4 }), 384, "a network");
    expect(try_plan(3, (size_t[]){ 64, 32, 64 }, (int[]){ 0, 1, 2 },
                    (int[]){ 1, 2, 3 }), 96, "a chain of three");
    expect(try_plan(4, (size_t[]){ 8, 8, 8, 8 }, (int[]){ 0, 1, 2, 3 },
                    (int[]){ 0, 1, 2, 3 }), 8, "one at a time");
    uint32_t r = 1;
    for (int round = 0; round < 500; round++) {
        size_t size[MOST], n = 1 + (size_t)round % MOST;
        int first[MOST], last[MOST];
        for (size_t i = 0; i < n; i++) {
            r = r * 1664525u + 1013904223u;
            size[i] = 8 * (1 + (r >> 20) % 50);
            first[i] = (int)((r >> 8) % 20);
            last[i] = first[i] + (int)((r >> 16) % 6);
        }
        try_plan(n, size, first, last);
    }
    puts("exercise B.2 passed");
    return 0;
}
