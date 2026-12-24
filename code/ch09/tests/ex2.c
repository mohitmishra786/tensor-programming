/* Test for exercise 9.2. */
#include "check.h"

tn_status blas_matmul_any(tn_tensor *c, const tn_tensor *a,
                          const tn_tensor *b);

/* A rows x cols matrix with three unused floats after each stored row.
   flip: store its transpose. */
static tn_tensor matrix(size_t rows, size_t cols, int flip,
                        uint64_t seed, tn_tensor *whole)
{
    tn_tensor v;
    size_t shape[] = { flip ? cols : rows, (flip ? rows : cols) + 3 };
    MUST(tn_create(whole, TN_F32, 2, shape));
    MUST(tn_random(whole, seed));
    MUST(tn_slice(&v, whole, 1, 0, shape[1] - 3, 1));
    if (flip)
        MUST(tn_transpose(&v, &v, 0, 1));
    return v;
}

int main(void)
{
    enum { M = 7, N = 11, K = 5 };
    int failures = 0;
    for (int way = 0; way < 4; way++) {
        tn_tensor wa, wb, wc, w0;
        tn_tensor a = matrix(M, K, way & 1, 1, &wa);
        tn_tensor b = matrix(K, N, way >> 1, 2, &wb);
        tn_tensor c = matrix(M, N, 0, 3, &wc);
        tn_tensor before = matrix(M, N, 0, 3, &w0);
        tn_status s = blas_matmul_any(&c, &a, &b);
        if (s != TN_OK
            || !(tn_check_matmul(&c, &before, &a, &b) <= 1.0)) {
            printf("FAIL A %s, B %s: %s\n",
                   way & 1 ? "transposed" : "by rows",
                   way >> 1 ? "transposed" : "by rows", tn_strerror(s));
            failures++;
        }
        /* every second column: no neighbour in either direction */
        tn_tensor holes = a;
        holes.stride[0] = 2;
        holes.stride[1] = 40;
        failures += blas_matmul_any(&c, &holes, &b) == TN_OK;
        tn_free(&wa);
        tn_free(&wb);
        tn_free(&wc);
        tn_free(&w0);
    }
    printf("exercise 9.2: %d failures\n", failures);
    return failures != 0;
}
