/* A kernel that stores into C where it should add. */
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
    for (size_t y = 0; y < TN_MR; y++)
        for (size_t x = 0; x < TN_NR; x++)
            c[y * TN_NR + x] = sum[y][x]; /* should be += */
}
// ANCHOR_END: bug

/* Multiply a 4 x k matrix of ones by a k x 8 matrix of ones, starting
   from C = 0. Every element of the result is k. */
static float corner(size_t k, size_t kc)
{
    tn_tensor a, b;
    float c[TN_MR * TN_NR] = { 0.0f };
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ TN_MR, k }));
    MUST(tn_create(&b, TN_F32, 2, (size_t[]){ k, TN_NR }));
    MUST(tn_fill(&a, 1.0f));
    MUST(tn_fill(&b, 1.0f));
    float *pa = tn_f32(&a), *pb = tn_f32(&b); /* all ones, any order */
    for (size_t p = 0; p < k; p += kc)
        bad_kernel(k - p < kc ? k - p : kc, pa + p * TN_MR,
                   pb + p * TN_NR, c);
    tn_free(&a);
    tn_free(&b);
    return c[0];
}

int main(void)
{
    puts("kc = 512");
    for (size_t k = 510; k <= 514; k++)
        printf("  k = %zu, c[0][0] = %g\n", k, corner(k, 512));
    puts("\nkc = 5");
    for (size_t k = 4; k <= 7; k++)
        printf("  k = %zu, c[0][0] = %g\n", k, corner(k, 5));
    return 0;
}
