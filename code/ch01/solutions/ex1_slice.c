/* Solution 1.1.
 *
 * Element j of the slice is element start + j * step of t, so its offset
 * is start * stride + j * (step * stride). The first part moves the data
 * pointer, the second part is the new stride.
 *
 * The common wrong answer checks start + count * step <= shape. That
 * refuses the legal slice 0, 2, 4 of a dimension of 5, because the last
 * element is start + (count - 1) * step. With a large step the product
 * also overflows and the check passes. Dividing avoids both.
 */
#include "tensor.h"

tn_status my_slice(tn_tensor *view, const tn_tensor *t, int dim,
                   size_t start, size_t count, ptrdiff_t step);

tn_status my_slice(tn_tensor *view, const tn_tensor *t, int dim,
                   size_t start, size_t count, ptrdiff_t step)
{
    size_t n = t->shape[dim];
    if (count > 0) {
        if (start >= n)
            return TN_ERR_ARG;
        size_t room = step > 0 ? (n - 1 - start) / (size_t)step
                               : start / (0 - (size_t)step);
        if (count - 1 > room)
            return TN_ERR_ARG;
    } else if (start > n) {
        return TN_ERR_ARG;
    }
    *view = *t;
    if (count > 0)
        view->data = tn_f32(t) + (ptrdiff_t)start * t->stride[dim];
    view->shape[dim] = count;
    if (count > 1)
        view->stride[dim] = t->stride[dim] * step;
    view->owner = 0;
    return TN_OK;
}
