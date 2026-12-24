/* A product that uses the full kernel for every tile, edges included.
   Usage: edge_write view | infinity | owned
   view: C is the left half of a wider matrix. infinity: the same, with
   one infinite element in A. owned: C has a buffer of its own. */
#include "check.h"
#include "pack.h"

// ANCHOR: bug
static void multiply_bad(const float *pa, const float *pb, tn_tensor *c,
                         size_t k)
{
    for (size_t j = 0; j < c->shape[1]; j += TN_NR)
        for (size_t i = 0; i < c->shape[0]; i += TN_MR)
            tn_kernel_c(k, pa + i * k, pb + j * k, tn_at(c, i, j),
                        c->stride[0]); /* 4 x 8, also at the edge */
}
// ANCHOR_END: bug

/* The sign of a NaN differs between processors, so leave it out. */
static void print_number(float x)
{
    if (isnan(x))
        printf(" nan");
    else
        printf("%4g", x);
}

int main(int argc, char **argv)
{
    enum { M = 4, N = 6, K = 2, COLS = 12 };
    const char *mode = argc > 1 ? argv[1] : "view";
    int owned = strcmp(mode, "owned") == 0;
    float a[M * K], b[K * N], pa[TN_MR * K], pb[K * TN_NR];
    for (int i = 0; i < M * K; i++)
        a[i] = 1.0f;
    for (int i = 0; i < K * N; i++)
        b[i] = 1.0f;
    if (strcmp(mode, "infinity") == 0)
        a[1 * K] = INFINITY; /* row 1 */
    tn_pack_a(pa, a, K, M, K, TN_MR);
    tn_pack_b(pb, b, N, K, N, TN_NR);

    tn_tensor whole, c;
    MUST(tn_create(&whole, TN_F32, 2,
                   (size_t[]){ M, owned ? N : COLS }));
    MUST(tn_fill(&whole, 0.0f));
    c = whole;
    c.shape[1] = N;
    multiply_bad(pa, pb, &c, K);
    for (size_t i = 0; i < M; i++, putchar('\n'))
        for (size_t j = 0; j < whole.shape[1]; j++)
            print_number(*tn_at(&whole, i, j));
    tn_free(&whole);
    return 0;
}
