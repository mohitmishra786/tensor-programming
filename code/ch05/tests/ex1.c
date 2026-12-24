/* Test for exercise 5.1. */
#include <stdio.h>

size_t largest_kc(size_t l1_bytes, size_t ways, size_t mr, size_t nr);

int main(void)
{
    static const struct {
        size_t l1, ways, mr, nr, kc;
    } want[] = {
        { 32 * 1024, 8, 4, 8, 512 },   /* EPYC 7763 */
        { 48 * 1024, 12, 4, 8, 768 },  /* recent Xeons */
        { 64 * 1024, 4, 4, 8, 1024 },  /* Neoverse N2 */
        { 32 * 1024, 8, 6, 16, 170 },  /* the AVX2 tile of chapter 7 */
        { 64 * 1024, 4, 8, 12, 512 },  /* the NEON tile of chapter 7 */
    };
    int failures = 0;
    for (size_t i = 0; i < sizeof want / sizeof want[0]; i++) {
        size_t kc = largest_kc(want[i].l1, want[i].ways, want[i].mr,
                               want[i].nr);
        if (kc != want[i].kc) {
            printf("FAIL %zu KiB, %zu ways, %zu x %zu tile: kc is %zu, "
                   "expected %zu\n", want[i].l1 / 1024, want[i].ways,
                   want[i].mr, want[i].nr, kc, want[i].kc);
            failures++;
        }
    }
    printf("exercise 5.1: %d failures\n", failures);
    return failures != 0;
}
