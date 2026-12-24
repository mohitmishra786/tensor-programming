#include "ops.h"

#include <stddef.h>

// ANCHOR: broadcast
tn_status tn_broadcast(tn_tensor *view, const tn_tensor *t, int ndim,
                       const size_t *shape)
{
    if (view == NULL || t == NULL || shape == NULL || ndim < t->ndim
        || ndim > TN_MAX_DIMS || (view == t && t->owner))
        return TN_ERR_ARG;
    tn_tensor r = *t;
    r.ndim = ndim;
    r.owner = 0;
    for (int d = 0; d < ndim; d++) {
        int from = d - (ndim - t->ndim); /* negative if t has none */
        size_t size = from < 0 ? 1 : t->shape[from];
        if (size != shape[d] && size != 1)
            return TN_ERR_SHAPE;
        r.shape[d] = shape[d];
        r.stride[d] = from >= 0 && size > 1 ? t->stride[from] : 0;
    }
    *view = r;
    return TN_OK;
}
// ANCHOR_END: broadcast

// ANCHOR: row
/* One row. The first two cases are the common ones, and in them the
   compiler knows the strides and can use vectors. */
#define ROW(OP)                                                        \
    if (so == 1 && sa == 1 && sb == 1)                                 \
        for (size_t i = 0; i < n; i++)                                 \
            out[i] = a[i] OP b[i];                                     \
    else if (so == 1 && sa == 1 && sb == 0)                            \
        for (size_t i = 0; i < n; i++)                                 \
            out[i] = a[i] OP *b;                                       \
    else                                                               \
        for (size_t i = 0; i < n; i++, out += so, a += sa, b += sb)    \
            *out = *a OP *b;                                           \
    break

static void apply_row(tn_op op, size_t n, float *out, ptrdiff_t so,
                      const float *a, ptrdiff_t sa, const float *b,
                      ptrdiff_t sb)
{
    switch (op) {
    case TN_ADD: ROW(+);
    case TN_SUB: ROW(-);
    case TN_MUL: ROW(*);
    case TN_DIV: ROW(/);
    }
}
// ANCHOR_END: row

/* The same tensor with dimensions of size 1 in front, four in all. */
static tn_tensor four_dims(const tn_tensor *t)
{
    tn_tensor r = *t;
    int more = TN_MAX_DIMS - t->ndim;
    for (int d = TN_MAX_DIMS - 1; d >= 0; d--) {
        r.shape[d] = d < more ? 1 : t->shape[d - more];
        r.stride[d] = d < more ? 0 : t->stride[d - more];
    }
    r.ndim = TN_MAX_DIMS;
    return r;
}

/* The first element of the row (i, j, k) of a tensor with four
   dimensions. */
static float *row(const tn_tensor *t, size_t i, size_t j, size_t k)
{
    return tn_f32(t) + (ptrdiff_t)i * t->stride[0]
                     + (ptrdiff_t)j * t->stride[1]
                     + (ptrdiff_t)k * t->stride[2];
}

// ANCHOR: apply
tn_status tn_apply(tn_tensor *out, tn_op op, const tn_tensor *a,
                   const tn_tensor *b)
{
    if (out == NULL || a == NULL || b == NULL || op > TN_DIV
        || out->dtype != TN_F32 || a->dtype != TN_F32
        || b->dtype != TN_F32)
        return TN_ERR_ARG;
    for (int d = 0; d < out->ndim; d++)
        if (out->shape[d] > 1 && out->stride[d] == 0)
            return TN_ERR_STRIDE; /* all results in the same place */
    tn_tensor x, y, o = four_dims(out);
    tn_status s = tn_broadcast(&x, a, out->ndim, out->shape);
    if (s == TN_OK)
        s = tn_broadcast(&y, b, out->ndim, out->shape);
    if (s != TN_OK)
        return s;
    x = four_dims(&x);
    y = four_dims(&y);
    for (size_t i = 0; i < o.shape[0]; i++)
        for (size_t j = 0; j < o.shape[1]; j++)
            for (size_t k = 0; k < o.shape[2]; k++)
                apply_row(op, o.shape[3], row(&o, i, j, k), o.stride[3],
                          row(&x, i, j, k), x.stride[3],
                          row(&y, i, j, k), y.stride[3]);
    return TN_OK;
}
// ANCHOR_END: apply
