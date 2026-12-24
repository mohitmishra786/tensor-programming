#include "quant.h"

#include "matmul.h"

#include <math.h>
#include <string.h>

// ANCHOR: row
float tn_q8_row(const float *x, int8_t *q, size_t n)
{
    float largest = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float size = fabsf(x[i]);
        largest = size > largest ? size : largest;
    }
    float inverse = largest < 1e-36f ? 0.0f : 127.0f / largest;
    for (size_t i = 0; i < n; i++) {
        /* Round as in chapter 10. The last byte is the integer. */
        float shifted = x[i] * inverse + 0x1.8p23f;
        uint32_t bits;
        memcpy(&bits, &shifted, sizeof bits);
        q[i] = (int8_t)(bits & 0xff);
    }
    return largest < 1e-36f ? 0.0f : largest / 127.0f;
}
// ANCHOR_END: row

tn_status tn_q8_create(tn_q8 *q, const tn_tensor *w)
{
    if (q == NULL || w == NULL || w->ndim != 2 || w->dtype != TN_F32)
        return TN_ERR_ARG;
    size_t rows = w->shape[0], cols = w->shape[1];
    if (cols > 1 && w->stride[1] != 1)
        return TN_ERR_STRIDE;
    tn_q8 r = { 0 };
    tn_status s = tn_create(&r.data, TN_I8, 2, w->shape);
    if (s == TN_OK)
        s = tn_create(&r.scale, TN_F32, 2, (size_t[]){ rows, 1 });
    if (s != TN_OK) {
        tn_q8_free(&r);
        return s;
    }
    for (size_t i = 0; i < rows; i++)
        tn_f32(&r.scale)[i] = tn_q8_row(
            tn_at(w, i, 0), (int8_t *)r.data.data + i * cols, cols);
    *q = r;
    return TN_OK;
}

void tn_q8_free(tn_q8 *q)
{
    tn_free(&q->data);
    tn_free(&q->scale);
}

// ANCHOR: matmul
tn_status tn_q8_matmul(tn_tensor *y, const tn_tensor *x, const tn_q8 *w,
                       int threads)
{
    if (y == NULL || x == NULL || w == NULL || threads < 0
        || y->ndim != 2 || x->ndim != 2 || y->dtype != TN_F32
        || x->dtype != TN_F32)
        return TN_ERR_ARG;
    size_t m = x->shape[0], rows = w->data.shape[0];
    size_t cols = w->data.shape[1];
    if (x->shape[1] != cols || y->shape[0] != m || y->shape[1] != rows)
        return TN_ERR_SHAPE;
    if ((cols > 1 && x->stride[1] != 1)
        || (rows > 1 && y->stride[1] != 1))
        return TN_ERR_STRIDE;
    if (cols > TN_DOT_I8_MAX) /* the sum may not fit in 32 bits */
        return TN_ERR_OVERFLOW;
    tn_q8 qx;
    tn_status s = tn_q8_create(&qx, x);
    if (s != TN_OK)
        return s;
    const int8_t *a = qx.data.data, *b = w->data.data;
    tn_dot_i8_fn *dot = tn_current_dot_i8();
    double work = (double)m * (double)rows * (double)cols;
    threads = tn_choose_threads(threads, work);
#pragma omp parallel for num_threads(threads) if (threads > 1)
    for (size_t j = 0; j < rows; j++)
        for (size_t i = 0; i < m; i++) {
            int32_t sum = dot(a + i * cols, b + j * cols, cols);
            *tn_at(y, i, j) += (float)sum * tn_f32(&qx.scale)[i]
                               * tn_f32(&w->scale)[j];
        }
    tn_q8_free(&qx);
    return TN_OK;
}
// ANCHOR_END: matmul
