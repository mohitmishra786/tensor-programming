/* A kernel that steps from row to row of C by the width of the tile. */
#include "check.h"
#include "pack.h"

// ANCHOR: bug
static void bad_kernel(size_t k, const float *a, const float *b,
                       float *c)
{
    float sum[TN_MR][TN_NR] = { { 0.0f } };
    for (size_t p = 0; p < k; p++, a += TN_MR, b += TN_NR)
        for (size_t y = 0; y < TN_MR; y++)
            for (size_t x = 0; x < TN_NR; x++)
                sum[y][x] += a[y] * b[x];
    for (size_t y = 0; y < TN_MR; y++, c += TN_NR) /* not the stride */
        for (size_t x = 0; x < TN_NR; x++)
            c[x] += sum[y][x];
}
// ANCHOR_END: bug

int main(void)
{
    enum { K = 3 };
    float a[TN_MR * K], b[K * TN_NR];
    for (int i = 0; i < TN_MR * K; i++)
        a[i] = 1.0f;
    for (int i = 0; i < K * TN_NR; i++)
        b[i] = 1.0f;
    for (size_t cols = TN_NR; cols <= 12; cols += 4) {
        tn_tensor c;
        MUST(tn_create(&c, TN_F32, 2, (size_t[]){ TN_MR, cols }));
        MUST(tn_fill(&c, 0.0f));
        bad_kernel(K, a, b, tn_f32(&c));
        printf("%sC with %zu columns\n", cols > TN_NR ? "\n" : "", cols);
        for (size_t i = 0; i < TN_MR; i++, putchar('\n'))
            for (size_t j = 0; j < cols; j++)
                printf("%3g", *tn_at(&c, i, j));
        tn_free(&c);
    }
    return 0;
}
