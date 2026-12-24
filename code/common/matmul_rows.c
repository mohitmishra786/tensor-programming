#include "matmul.h"

#include "vec.h"

static int rows_fit(const tn_tensor *t)
{
    return t != NULL && t->ndim == 2 && t->dtype == TN_F32
           && (t->shape[1] < 2 || t->stride[1] == 1);
}

// ANCHOR: rows
tn_status tn_matmul_rows(tn_tensor *y, const tn_tensor *x,
                         const tn_tensor *w, int threads)
{
    if (!rows_fit(y) || !rows_fit(x) || !rows_fit(w) || threads < 0)
        return TN_ERR_ARG;
    size_t m = x->shape[0], rows = w->shape[0], cols = w->shape[1];
    if (x->shape[1] != cols || y->shape[0] != m || y->shape[1] != rows)
        return TN_ERR_SHAPE;
    double work = (double)m * (double)rows * (double)cols;
    threads = tn_choose_threads(threads, work);
#pragma omp parallel for num_threads(threads) if (threads > 1)
    for (size_t j = 0; j < rows; j++)
        for (size_t i = 0; i < m; i++)
            *tn_at(y, i, j) += tn_dot(tn_at(x, i, 0), tn_at(w, j, 0),
                                      cols);
    return TN_OK;
}
// ANCHOR_END: rows
