/* Solution 9.2.
 *
 * If A is a transposed view, the memory holds a matrix of shape k x m,
 * by rows, and its rows are stride[1] apart. That number is lda, and
 * CblasTrans says that the product needs the transpose. M, N and K
 * describe the product, so they stay as they are.
 *
 * The common wrong answer passes CblasTrans and the old lda, which is
 * stride[0], or 1. The library then returns with an error message. A
 * second one exchanges M and K as well.
 */
#include "../blas.h"
#include "matmul.h"

#include <limits.h>

tn_status blas_matmul_any(tn_tensor *c, const tn_tensor *a,
                          const tn_tensor *b);

// ANCHOR: layout
/* How is t stored, and how far apart are the rows in memory? */
static int layout(const tn_tensor *t, enum CBLAS_TRANSPOSE *trans,
                  int *ld)
{
    int by_rows = t->stride[1] == 1;
    ptrdiff_t apart = by_rows ? t->stride[0] : t->stride[1];
    size_t length = by_rows ? t->shape[1] : t->shape[0];
    *trans = by_rows ? CblasNoTrans : CblasTrans;
    if (!by_rows && t->stride[0] != 1)
        return 0;
    if (apart < 1 || (size_t)apart < length || apart > INT_MAX)
        return 0;
    *ld = (int)apart;
    return 1;
}
// ANCHOR_END: layout

tn_status blas_matmul_any(tn_tensor *c, const tn_tensor *a,
                          const tn_tensor *b)
{
    enum CBLAS_TRANSPOSE ta, tb, tc;
    int lda, ldb, ldc;
    tn_status s = tn_matmul_check(c, a, b, 0);
    if (s != TN_OK)
        return s;
    size_t m = c->shape[0], n = c->shape[1], k = a->shape[1];
    if (m > INT_MAX || n > INT_MAX || k > INT_MAX)
        return TN_ERR_OVERFLOW;
    if (!layout(a, &ta, &lda) || !layout(b, &tb, &ldb)
        || !layout(c, &tc, &ldc) || tc != CblasNoTrans)
        return TN_ERR_STRIDE;
    cblas_sgemm(CblasRowMajor, ta, tb, (int)m, (int)n, (int)k, 1.0f,
                tn_f32(a), lda, tn_f32(b), ldb, 1.0f, tn_f32(c), ldc);
    return TN_OK;
}
