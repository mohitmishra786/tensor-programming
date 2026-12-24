/* Part of one product, for Cachegrind to count.
   Usage: misses ORDER N ROW, with ROW elements from row to row. */
#include "../orders.h"
#include "count.h"

enum { PART = 32 };

int main(int argc, char **argv)
{
    if (argc != 4)
        return 2;
    int o = 0;
    while (o < WITH_BT && strcmp(argv[1], orders[o].name) != 0)
        o++;
    size_t n = strtoul(argv[2], NULL, 10);
    size_t row = strtoul(argv[3], NULL, 10);
    if (o == WITH_BT || n < PART || row < n)
        return 2;
    tn_tensor a = padded(n, row, 1), b = padded(n, row, 2);
    tn_tensor c = padded(n, row, 3);
    CACHEGRIND_START_INSTRUMENTATION;
    run_part(&orders[o], PART, &c, &a, &b);
    CACHEGRIND_STOP_INSTRUMENTATION;
    printf("%g\n", *tn_at(&c, 0, 0));
    tn_free(&a);
    tn_free(&b);
    tn_free(&c);
    return 0;
}
