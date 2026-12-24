/* The BLAS product against a sum in double precision, with the bound of
   chapter 2. All three matrices are views into larger ones, and the
   frame around C must keep every bit. */
#include "../blas.h"
#include "check.h"
#include "matmul.h"

static tn_tensor framed(size_t rows, size_t cols, uint64_t seed)
{
    tn_tensor t;
    MUST(tn_create(&t, TN_F32, 2, (size_t[]){ rows + 2, cols + 3 }));
    MUST(tn_random(&t, seed));
    return t;
}

static tn_tensor inner(const tn_tensor *whole)
{
    tn_tensor v = *whole;
    v.data = tn_at(whole, 1, 1);
    v.shape[0] -= 2;
    v.shape[1] -= 3;
    v.owner = 0;
    return v;
}

/* The largest error as a fraction of its bound, 2 for a hit frame. */
static double error(size_t m, size_t k, size_t n)
{
    tn_tensor fa = framed(m, k, 1), fb = framed(k, n, 2);
    tn_tensor before = framed(m, n, 3), after = framed(m, n, 3);
    tn_tensor a = inner(&fa), b = inner(&fb);
    tn_tensor c0 = inner(&before), c = inner(&after);
    MUST(blas_matmul(&c, &a, &b));
    double worst = tn_check_matmul(&c, &c0, &a, &b);
    for (size_t i = 0; i < m + 2; i++)
        for (size_t j = 0; j < n + 3; j++)
            if ((i < 1 || i > m || j < 1 || j > n)
                && *tn_at(&after, i, j) != *tn_at(&before, i, j))
                worst = 2.0;
    tn_free(&fa);
    tn_free(&fb);
    tn_free(&before);
    tn_free(&after);
    return worst;
}

int main(void)
{
    static const size_t sizes[] = { 0, 1, 2, 7, 16, 33, 120 };
    enum { S = sizeof sizes / sizeof sizes[0] };
    int failures = 0, shapes = 0;
    double worst = 0.0;
    for (int several = 0; several < 2; several++) {
        blas_use_threads(several);
        for (size_t i = 0; i < S * S * S; i++, shapes++) {
            size_t m = sizes[i % S], k = sizes[i / S % S];
            size_t n = sizes[i / S / S];
            double e = error(m, k, n);
            if (!(e <= 1.0) && failures++ < 5)
                printf("FAIL m=%zu k=%zu n=%zu\n", m, k, n);
            worst = fmax(worst, e);
        }
        worst = fmax(worst, error(301, 500, 270));
    }
    failures += !(worst <= 1.0);

    /* rows closer together than they are long */
    tn_tensor a = framed(1, 1, 1), bad = a;
    bad.stride[0] = 2;
    failures += blas_matmul(&bad, &a, &a) == TN_OK;
    tn_free(&a);

    // ANCHOR: huge
    /* 2^32 + 3 columns are 3 columns in an int. No data is read. */
    size_t k = ((size_t)1 << 32) + 3;
    float x = 0.0f;
    tn_tensor row = { 2, { 1, k }, { (ptrdiff_t)k, 1 }, &x, TN_F32, 0 };
    tn_tensor column = { 2, { k, 1 }, { 1, 1 }, &x, TN_F32, 0 };
    tn_tensor one = { 2, { 1, 1 }, { 1, 1 }, &x, TN_F32, 0 };
    failures += blas_matmul(&one, &row, &column) != TN_ERR_OVERFLOW;
    // ANCHOR_END: huge
    fprintf(stderr, "%s\n", blas_describe());
    printf("%d shapes, largest error %.3f of the bound, %d failures\n",
           shapes + 2, worst, failures);
    return failures != 0;
}
