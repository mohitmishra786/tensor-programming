/* Test the plain matrix product, which later chapters trust. */
#include "check.h"
#include "matmul.h"

static int failures, products;
static double worst;

// ANCHOR: random
/* A random matrix whose rows and columns are both strided: every second
   row and column of a larger one. The caller frees *whole. */
static tn_tensor strided(tn_tensor *whole, size_t rows, size_t cols,
                         uint64_t seed)
{
    tn_tensor v;
    MUST(tn_create(whole, TN_F32, 2,
                   (size_t[]){ 2 * rows, 2 * cols }));
    MUST(tn_random(whole, seed));
    MUST(tn_slice(&v, whole, 0, 0, rows, 2));
    MUST(tn_slice(&v, &v, 1, 0, cols, 2));
    return v;
}
// ANCHOR_END: random

static void test_shape(size_t m, size_t k, size_t n, uint64_t seed)
{
    tn_tensor wa, wb, wc, w0;
    tn_tensor a = strided(&wa, m, k, seed);
    tn_tensor b = strided(&wb, k, n, seed + 1);
    tn_tensor c = strided(&wc, m, n, seed + 2);
    tn_tensor c0 = strided(&w0, m, n, seed + 2);
    MUST(tn_matmul_ref(&c, &a, &b));
    double r = tn_check_matmul(&c, &c0, &a, &b);
    worst = fmax(worst, r);
    products++;
    int bad = r > 1.0;
    /* the rows and columns between ours must not change */
    for (size_t i = 0; i < 2 * m; i++)
        for (size_t j = 0; j < 2 * n; j++)
            if (i % 2 || j % 2)
                bad |= *tn_at(&wc, i, j) != *tn_at(&w0, i, j);
    if (bad) {
        failures++;
        printf("FAIL m=%zu k=%zu n=%zu seed=%llu\n", m, k, n,
               (unsigned long long)seed);
    }
    tn_free(&wa);
    tn_free(&wb);
    tn_free(&wc);
    tn_free(&w0);
}

int main(void)
{
    // ANCHOR: sizes
    static const size_t size[] = { 0, 1, 2, 3, 7, 16 };
    enum { SIZES = sizeof size / sizeof size[0] };
    for (int i = 0; i < SIZES; i++)
        for (int j = 0; j < SIZES; j++)
            for (int l = 0; l < SIZES; l++)
                test_shape(size[i], size[j], size[l],
                           (uint64_t)(100 * i + 10 * j + l));
    // ANCHOR_END: sizes
    printf("%d products, largest error %.2f of the bound, "
           "%d failures\n", products, worst, failures);
    return failures != 0;
}
