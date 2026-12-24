#include "matmul.h"

static size_t min_size(size_t a, size_t b)
{
    return a < b ? a : b;
}

tn_status tn_matmul_blocked(tn_tensor *c, const tn_tensor *a,
                            const tn_tensor *b, size_t kc, size_t nc)
{
    tn_status s = tn_matmul_check(c, a, b, 1);
    if (s != TN_OK)
        return s;
    if (kc == 0 || nc == 0)
        return TN_ERR_ARG;
    size_t m = c->shape[0], n = c->shape[1], k = a->shape[1];
    if (m == 0 || n == 0 || k == 0)
        return TN_OK;
    // ANCHOR: blocked
    for (size_t p0 = 0; p0 < k; p0 += kc) {
        size_t p1 = p0 + min_size(kc, k - p0);
        for (size_t j0 = 0; j0 < n; j0 += nc) {
            size_t width = min_size(nc, n - j0);
            for (size_t i = 0; i < m; i++) {
                float *restrict ci = tn_at(c, i, j0);
                for (size_t p = p0; p < p1; p++) {
                    float aip = *tn_at(a, i, p);
                    const float *bp = tn_at(b, p, j0);
                    for (size_t j = 0; j < width; j++)
                        ci[j] += aip * bp[j];
                }
            }
        }
    }
    // ANCHOR_END: blocked
    return TN_OK;
}
