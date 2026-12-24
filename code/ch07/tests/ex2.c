/* Test for exercise 7.2. */
#include "check.h"
#include "pack.h"

void kernel_rows(size_t m, size_t k, const float *a, const float *b,
                 float *c, ptrdiff_t rs);

int main(void)
{
    enum { K = 7, COLS = 20 };
    if (tn_best_isa() == TN_ISA_C) {
        puts("exercise 7.2 needs AVX2 or NEON");
        return 1;
    }
    size_t mr = tn_current_kernel()->mr, nr = tn_current_kernel()->nr;
    float a[K * 8], b[K * 16], c[9 * COLS];
    int failures = 0;
    for (size_t m = 1; m <= mr; m++) {
        for (size_t p = 0; p < K; p++) {
            for (size_t y = 0; y < mr; y++) /* poison behind row m */
                a[p * mr + y] = y < m ? (float)(p + 2 * y + 1) : NAN;
            for (size_t x = 0; x < nr; x++)
                b[p * nr + x] = (float)(3 * p + x);
        }
        for (size_t i = 0; i < 9 * COLS; i++)
            c[i] = (float)(i % 5);
        kernel_rows(m, K, a, b, c, COLS);
        int bad = 0;
        for (size_t y = 0; y < 9; y++)
            for (size_t x = 0; x < COLS; x++) {
                float want = (float)((y * COLS + x) % 5);
                for (size_t p = 0; y < m && x < nr && p < K; p++)
                    want += a[p * mr + y] * b[p * nr + x];
                bad += !(c[y * COLS + x] == want); /* exact integers */
            }
        if (bad) {
            printf("FAIL %zu rows: %d wrong elements\n", m, bad);
            failures++;
        }
    }
    printf("exercise 7.2: %d failures\n", failures);
    return failures != 0;
}
