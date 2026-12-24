#include "matmul.h"

tn_status tn_matmul_check(const tn_tensor *c, const tn_tensor *a,
                          const tn_tensor *b, int rows)
{
    const tn_tensor *all[3] = { c, a, b };
    for (int i = 0; i < 3; i++)
        if (all[i] == NULL || all[i]->ndim != 2
            || all[i]->dtype != TN_F32)
            return TN_ERR_ARG;
    if (a->shape[1] != b->shape[0] || c->shape[0] != a->shape[0]
        || c->shape[1] != b->shape[1])
        return TN_ERR_SHAPE;
    for (int i = 0; rows && i < 3; i++)
        if (all[i]->stride[1] != 1)
            return TN_ERR_STRIDE;
    return TN_OK;
}

tn_status tn_matmul_ref(tn_tensor *c, const tn_tensor *a,
                        const tn_tensor *b)
{
    tn_status s = tn_matmul_check(c, a, b, 0);
    if (s != TN_OK)
        return s;
    for (size_t i = 0; i < c->shape[0]; i++)
        for (size_t j = 0; j < c->shape[1]; j++) {
            float sum = *tn_at(c, i, j);
            for (size_t p = 0; p < a->shape[1]; p++)
                sum += *tn_at(a, i, p) * *tn_at(b, p, j);
            *tn_at(c, i, j) = sum;
        }
    return TN_OK;
}

tn_status tn_matmul_ikj(tn_tensor *c, const tn_tensor *a,
                        const tn_tensor *b)
{
    tn_status s = tn_matmul_check(c, a, b, 1);
    if (s != TN_OK)
        return s;
    size_t m = c->shape[0], n = c->shape[1], k = a->shape[1];
    // ANCHOR: ikj
    for (size_t i = 0; i < m; i++) {
        float *restrict ci = tn_at(c, i, 0);
        for (size_t p = 0; p < k; p++) {
            float aip = *tn_at(a, i, p);
            const float *bp = tn_at(b, p, 0);
            for (size_t j = 0; j < n; j++)
                ci[j] += aip * bp[j];
        }
    }
    // ANCHOR_END: ikj
    return TN_OK;
}
