#include "blas.h"

#include "matmul.h"

#include <limits.h>
#include <stdio.h>
#include <unistd.h>

// ANCHOR: helpers
static int fits_int(size_t n)
{
    return n <= INT_MAX;
}

/* The distance between rows. BLAS wants at least the length of a row,
   and at least 1. With a single row any distance will do. */
static ptrdiff_t leading(const tn_tensor *t)
{
    size_t row = t->shape[1] > 0 ? t->shape[1] : 1;
    return t->shape[0] < 2 ? (ptrdiff_t)row : t->stride[0];
}
// ANCHOR_END: helpers

// ANCHOR: product
tn_status blas_matmul(tn_tensor *c, const tn_tensor *a,
                      const tn_tensor *b)
{
    tn_status s = tn_matmul_check(c, a, b, 1);
    if (s != TN_OK)
        return s;
    size_t m = c->shape[0], n = c->shape[1], k = a->shape[1];
    if (m == 0 || n == 0 || k == 0)
        return TN_OK;
    ptrdiff_t lda = leading(a), ldb = leading(b), ldc = leading(c);
    if (lda < (ptrdiff_t)k || ldb < (ptrdiff_t)n || ldc < (ptrdiff_t)n)
        return TN_ERR_STRIDE;
    if (!fits_int(m) || !fits_int((size_t)lda) || !fits_int((size_t)ldb)
        || !fits_int((size_t)ldc))
        return TN_ERR_OVERFLOW;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)m, (int)n, (int)k,
                1.0f, tn_f32(a), (int)lda, tn_f32(b), (int)ldb,
                1.0f, tn_f32(c), (int)ldc);
    return TN_OK;
}
// ANCHOR_END: product

#ifdef __APPLE__
void blas_use_threads(int several)
{
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (__builtin_available(macOS 15.0, *))
        BLASSetThreading(several ? BLAS_THREADING_MULTI_THREADED
                                 : BLAS_THREADING_SINGLE_THREADED);
#else
    (void)several; /* older versions have no such function */
#endif
}

const char *blas_describe(void)
{
    return "Accelerate";
}
#else
void blas_use_threads(int several)
{
    long all = sysconf(_SC_NPROCESSORS_ONLN);
    openblas_set_num_threads(several ? (int)all : 1);
}

const char *blas_describe(void)
{
    static char text[256];
    snprintf(text, sizeof text, "%s, kernel for %s",
             openblas_get_config(), openblas_get_corename());
    return text;
}
#endif
