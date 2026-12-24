/* The packed product with every kernel of this machine, compared with a
   double precision sum. C is a view inside a larger matrix, and its
   frame must keep every bit. */
#include "check.h"
#include "pack.h"

static tn_tensor matrix(size_t rows, size_t cols, uint64_t seed)
{
    tn_tensor t;
    MUST(tn_create(&t, TN_F32, 2, (size_t[]){ rows, cols }));
    MUST(tn_random(&t, seed));
    return t;
}

/* Adding +0.0 to -0.0 gives +0.0, so a stray zero leaves a trace. */
static tn_tensor framed(size_t m, size_t n)
{
    tn_tensor t = matrix(m + 2, n + 3, 3);
    for (size_t i = 0; i < m + 2; i++)
        for (size_t j = 0; j < n + 3; j++)
            if (i < 1 || i > m || j < 1 || j > n)
                *tn_at(&t, i, j) = -0.0f;
    return t;
}

static tn_tensor inner(tn_tensor *whole, size_t m, size_t n)
{
    tn_tensor c = *whole;
    c.data = tn_at(whole, 1, 1);
    c.shape[0] = m;
    c.shape[1] = n;
    return c;
}

/* The largest error as a fraction of its bound, more than 1 is bad. */
static double error(size_t m, size_t k, size_t n, const tn_blocks *bs)
{
    tn_tensor a = matrix(m, k, 1), b = matrix(k, n, 2);
    tn_tensor before = framed(m, n), after = framed(m, n);
    tn_tensor c0 = inner(&before, m, n), c = inner(&after, m, n);
    MUST(tn_matmul_packed(&c, &a, &b, bs));
    double worst = tn_check_matmul(&c, &c0, &a, &b);
    for (size_t i = 0; i < m + 2; i++)
        for (size_t j = 0; j < n + 3; j++)
            if ((i < 1 || i > m || j < 1 || j > n)
                && memcmp(tn_at(&after, i, j), tn_at(&before, i, j),
                          sizeof(float)) != 0)
                worst = 2.0;
    tn_free(&a);
    tn_free(&b);
    tn_free(&before);
    tn_free(&after);
    return worst;
}

int main(void)
{
    const tn_isa isa[2] = { TN_ISA_C, tn_best_isa() };
    int failures = 0;
    for (int v = 0; v < 2; v++) {
        MUST(tn_use_isa(isa[v]));
        const tn_kernel *kernel = tn_current_kernel();
        size_t mr = kernel->mr, nr = kernel->nr;
        const tn_blocks small = { 2 * mr, 5, 2 * nr };
        double worst = 0.0;
        int shapes = 0;
        static const size_t ks[] = { 0, 1, 2, 5, 11 };
        for (size_t m = 0; m <= 2 * mr + 1; m++)
            for (size_t n = 0; n <= 2 * nr + 1; n++)
                for (int i = 0; i < 5; i++, shapes++) {
                    double e = error(m, ks[i], n, &small);
                    if (e > 1.0 && failures++ < 5)
                        printf("FAIL m=%zu k=%zu n=%zu\n", m, ks[i], n);
                    worst = fmax(worst, e);
                }
        double e = error(101, 600, 77, NULL);
        failures += e > 1.0;
        printf("%s, %zu x %zu: %d shapes, largest error %.3f of the "
               "bound\n", tn_isa_name(isa[v]), mr, nr, shapes + 1,
               fmax(worst, e));
    }
    printf("%d failures\n", failures);
    return failures != 0;
}
