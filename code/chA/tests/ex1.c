/* Test for exercise A.1 */
#include <stdint.h>
#include <stdio.h>

uint16_t row_mask(size_t n, size_t from);

int main(void)
{
    for (size_t n = 0; n <= 100; n++)
        for (size_t from = 0; from <= 120; from++) {
            unsigned want = 0, got = row_mask(n, from);
            for (size_t i = 0; i < 16; i++)
                want |= (unsigned)(from + i < n) << i;
            if (got != want) {
                printf("FAIL n = %zu, from = %zu: mask %04x, "
                       "expected %04x\n", n, from, got, want);
                return 1;
            }
        }
    puts("exercise A.1 passed");
    return 0;
}
