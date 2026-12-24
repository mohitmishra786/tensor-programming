/* Views: other shapes and strides on the same buffer. */
#include "tensor.h"

size_t tn_count(const tn_tensor *t)
{
    size_t count = 1;
    for (int d = 0; d < t->ndim; d++)
        count *= t->shape[d];
    return count;
}

static int is_view_target(const tn_tensor *view, const tn_tensor *t)
{
    return view != NULL && t != NULL && !(view == t && t->owner);
}

// ANCHOR: transpose
tn_status tn_transpose(tn_tensor *view, const tn_tensor *t, int d0,
                       int d1)
{
    if (!is_view_target(view, t) || d0 < 0 || d1 < 0 || d0 >= t->ndim
        || d1 >= t->ndim)
        return TN_ERR_ARG;
    tn_tensor r = *t;
    r.shape[d0] = t->shape[d1];
    r.shape[d1] = t->shape[d0];
    r.stride[d0] = t->stride[d1];
    r.stride[d1] = t->stride[d0];
    r.owner = 0;
    *view = r;
    return TN_OK;
}
// ANCHOR_END: transpose

tn_status tn_slice(tn_tensor *view, const tn_tensor *t, int dim,
                   size_t start, size_t count, ptrdiff_t step)
{
    if (!is_view_target(view, t) || dim < 0 || dim >= t->ndim
        || step == 0 || start > t->shape[dim])
        return TN_ERR_ARG;
    if (count > 0) {
        /* Compare the steps we take with the steps there is room for.
           Computing the last index could overflow. */
        if (start == t->shape[dim])
            return TN_ERR_ARG;
        size_t room = step > 0
                          ? (t->shape[dim] - 1 - start) / (size_t)step
                          : start / (0 - (size_t)step);
        if (count - 1 > room)
            return TN_ERR_ARG;
    }
    tn_tensor r = *t;
    if (count > 0) /* start may be one past the end when count is 0 */
        r.data = (char *)t->data
                 + (ptrdiff_t)start * t->stride[dim]
                       * (ptrdiff_t)tn_dtype_size(t->dtype);
    r.shape[dim] = count;
    r.stride[dim] = count > 1 ? t->stride[dim] * step : t->stride[dim];
    r.owner = 0;
    *view = r;
    return TN_OK;
}

// ANCHOR: runs
/* Join neighbouring dimensions that one stride can walk through.
   Writes the size and the stride of each run, returns their number. */
static int find_runs(const tn_tensor *t, size_t *size, ptrdiff_t *step)
{
    int n = 0;
    for (int d = 0; d < t->ndim; d++) {
        ptrdiff_t whole = (ptrdiff_t)t->shape[d] * t->stride[d];
        if (t->shape[d] == 1)
            continue; /* one element: its stride is never used */
        if (n > 0 && step[n - 1] == whole) {
            size[n - 1] *= t->shape[d];
            step[n - 1] = t->stride[d];
        } else {
            size[n] = t->shape[d];
            step[n++] = t->stride[d];
        }
    }
    return n;
}
// ANCHOR_END: runs

// ANCHOR: reshape
/* Cut the runs of t into the new dimensions, from the last to the
   first. A new dimension must not reach across the end of a run. */
static tn_status cut_runs(tn_tensor *r, const tn_tensor *t)
{
    size_t size[TN_MAX_DIMS], done = 1;
    ptrdiff_t step[TN_MAX_DIMS];
    int run = find_runs(t, size, step) - 1;
    for (int d = r->ndim - 1; d >= 0; d--) {
        r->stride[d] = 1;
        if (r->shape[d] == 1)
            continue;
        if (done == size[run]) { /* this run is used up */
            run--;
            done = 1;
        }
        if (size[run] / done % r->shape[d] != 0)
            return TN_ERR_STRIDE;
        r->stride[d] = step[run] * (ptrdiff_t)done;
        done *= r->shape[d];
    }
    return TN_OK;
}
// ANCHOR_END: reshape

tn_status tn_reshape(tn_tensor *view, const tn_tensor *t, int ndim,
                     const size_t *shape)
{
    if (!is_view_target(view, t) || shape == NULL || ndim < 1
        || ndim > TN_MAX_DIMS)
        return TN_ERR_ARG;
    tn_tensor r = { .ndim = ndim, .dtype = t->dtype, .data = t->data };
    size_t count = 1;
    for (int d = ndim - 1; d >= 0; d--) {
        r.shape[d] = shape[d];
        r.stride[d] = (ptrdiff_t)count;
        if (!tn_mul_size(count, shape[d], &count))
            return TN_ERR_OVERFLOW;
    }
    if (count != tn_count(t))
        return TN_ERR_SHAPE;
    if (count > 0) {
        tn_status s = cut_runs(&r, t);
        if (s != TN_OK)
            return s;
    }
    *view = r;
    return TN_OK;
}
