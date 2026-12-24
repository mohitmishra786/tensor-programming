/* Compare every product of chapter 5 with a double precision sum. */
#include "check.h"
#include "../unpacked.h"

typedef tn_status (*matmul_fn)(tn_tensor *, const tn_tensor *,
                               const tn_tensor *);

/* Tiny blocks, so that small shapes reach every edge case. */
static const tn_blocks small = { 2 * TN_MR, 5, 2 * TN_NR };

static tn_status blocked(tn_tensor *c, const tn_tensor *a,
                         const tn_tensor *b)
{
    return tn_matmul_blocked(c, a, b, 5, 7);
}

static tn_status unpacked(tn_tensor *c, const tn_tensor *a,
                          const tn_tensor *b)
{
    return matmul_unpacked(c, a, b, &small);
}

static tn_status packed(tn_tensor *c, const tn_tensor *a,
                        const tn_tensor *b)
{
    return tn_matmul_packed(c, a, b, &small);
}

static tn_status packed_auto(tn_tensor *c, const tn_tensor *a,
                             const tn_tensor *b)
{
    return tn_matmul_packed(c, a, b, NULL);
}

static const struct {
    const char *name;
    matmul_fn run;
    int same_order; /* adds in the order of the reference */
} variants[] = {
    { "ref", tn_matmul_ref, 1 },
    { "ikj", tn_matmul_ikj, 1 },
    { "blocked", blocked, 1 },
    { "unpacked", unpacked, 0 },
    { "packed", packed, 0 },
    { "packed, default blocks", packed_auto, 0 },
};
enum { VARIANTS = sizeof variants / sizeof variants[0] };

static double worst[VARIANTS];
static int failures, shapes;

static tn_tensor matrix(size_t rows, size_t cols, uint64_t seed)
{
    tn_tensor t;
    MUST(tn_create(&t, TN_F32, 2, (size_t[]){ rows, cols }));
    MUST(tn_random(&t, seed));
    return t;
}

/* A matrix whose border, one row or column wide or more, holds -0.0.
   Adding +0.0 to that gives +0.0. So even a stray kernel that adds only
   zeros leaves a trace, if we compare bits. */
static tn_tensor framed(size_t m, size_t n)
{
    tn_tensor t = matrix(m + 2, n + 3, 3);
    for (size_t i = 0; i < m + 2; i++)
        for (size_t j = 0; j < n + 3; j++)
            if (i < 1 || i > m || j < 1 || j > n)
                *tn_at(&t, i, j) = -0.0f;
    return t;
}

/* C is a view inside a larger matrix, so a write past the end of a row
   lands in the frame. */
static void test_shape(size_t m, size_t k, size_t n)
{
    tn_tensor a = matrix(m, k, 1), b = matrix(k, n, 2);
    tn_tensor want = framed(m, n);
    shapes++;
    for (int v = 0; v < VARIANTS; v++) {
        tn_tensor before = framed(m, n);
        tn_tensor after = framed(m, n);
        tn_tensor c0 = before, c = after, w = want;
        c0.shape[0] = c.shape[0] = w.shape[0] = m;
        c0.shape[1] = c.shape[1] = w.shape[1] = n;
        c0.data = tn_at(&before, 1, 1);
        c.data = tn_at(&after, 1, 1);
        w.data = tn_at(&want, 1, 1);
        MUST(variants[v].run(&c, &a, &b));

        double r = tn_check_matmul(&c, &c0, &a, &b);
        int bad = r > 1.0;
        worst[v] = fmax(worst[v], r);
        for (size_t i = 0; i < m + 2; i++)
            for (size_t j = 0; j < n + 3; j++) {
                int inside = i >= 1 && i <= m && j >= 1 && j <= n;
                if (v == 0)
                    *tn_at(&want, i, j) = *tn_at(&after, i, j);
                if (inside && variants[v].same_order)
                    bad |= *tn_at(&after, i, j) != *tn_at(&want, i, j);
                if (!inside)
                    bad |= memcmp(tn_at(&after, i, j),
                                  tn_at(&before, i, j),
                                  sizeof(float)) != 0;
            }
        if (bad) {
            printf("FAIL %s, m=%zu k=%zu n=%zu\n", variants[v].name, m,
                   k, n);
            failures++;
        }
        tn_free(&before);
        tn_free(&after);
    }
    tn_free(&a);
    tn_free(&b);
    tn_free(&want);
}

static void expect(tn_status got, tn_status want, const char *what)
{
    if (got != want) {
        printf("FAIL %s: %s\n", what, tn_strerror(got));
        failures++;
    }
}

static void test_errors(void)
{
    tn_tensor a = matrix(4, 5, 1), b = matrix(5, 6, 2);
    tn_tensor c = matrix(4, 6, 3), t, big;
    tn_blocks uneven = { TN_MR + 1, 5, TN_NR };
    expect(tn_matmul_packed(&c, &b, &a, NULL), TN_ERR_SHAPE, "shape");
    expect(tn_matmul_packed(&c, &a, &b, &uneven), TN_ERR_ARG, "blocks");
    expect(tn_matmul_blocked(&c, &a, &b, 0, 1), TN_ERR_ARG, "kc = 0");
    MUST(tn_transpose(&t, &b, 0, 1));
    tn_tensor c2 = matrix(6, 6, 3);
    expect(tn_matmul_packed(&c2, &t, &b, NULL), TN_ERR_STRIDE,
           "transposed view");
    expect(tn_matmul_ref(&c2, &t, &b), TN_OK, "ref on a view");
    expect(tn_create(&big, TN_F32, 2, (size_t[]){ SIZE_MAX / 2, 4 }),
           TN_ERR_OVERFLOW, "overflow");
    expect(tn_create(&big, (tn_dtype)99, 2, (size_t[]){ 2, 2 }),
           TN_ERR_ARG, "unknown element type");
    expect(tn_transpose(&b, &b, 0, 1), TN_ERR_ARG, "an owner as view");

    /* No elements, but a k so large that a loop over it never ends. */
    tn_tensor e1, e2, e3;
    MUST(tn_create(&e1, TN_F32, 2, (size_t[]){ 0, SIZE_MAX }));
    MUST(tn_create(&e2, TN_F32, 2, (size_t[]){ SIZE_MAX, 0 }));
    MUST(tn_create(&e3, TN_F32, 2, (size_t[]){ 0, 0 }));
    expect(tn_matmul_blocked(&e3, &e1, &e2, 2, 1), TN_OK, "empty");
    expect(tn_matmul_packed(&e3, &e1, &e2, NULL), TN_OK, "empty");
    tn_free(&e1);
    tn_free(&e2);
    tn_free(&e3);
    tn_free(&a);
    tn_free(&b);
    tn_free(&c);
    tn_free(&c2);
}

int main(void)
{
    MUST(tn_use_isa(TN_ISA_C)); /* chapter 7 tests the other kernels */
    static const size_t size[] = { 0, 1, 3, 4, 5, 8, 9, 17 };
    enum { SIZES = sizeof size / sizeof size[0] };
    for (int i = 0; i < SIZES; i++)
        for (int j = 0; j < SIZES; j++)
            for (int l = 0; l < SIZES; l++)
                test_shape(size[i], size[j], size[l]);
    test_shape(65, 300, 40);
    test_errors();
    for (int v = 0; v < VARIANTS; v++)
        printf("%-24s largest error is %.3f of the bound\n",
               variants[v].name, worst[v]);
    printf("%d shapes, %d failures\n", shapes, failures);
    return failures != 0;
}
