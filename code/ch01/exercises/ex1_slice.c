/* Exercise 1.1. Write a slice.
 *
 * Keep `count` elements of dimension `dim`, starting at `start`, each
 * `step` further than the last. step may be negative and is never 0.
 * Move the data pointer, change one shape and one stride, and make sure
 * that the view does not own the buffer. Return TN_ERR_ARG if any
 * element would lie outside t.
 *     make exercise CH=01 N=1
 * The version below ignores start and step, and fails.
 */
#include "tensor.h"

tn_status my_slice(tn_tensor *view, const tn_tensor *t, int dim,
                   size_t start, size_t count, ptrdiff_t step);

tn_status my_slice(tn_tensor *view, const tn_tensor *t, int dim,
                   size_t start, size_t count, ptrdiff_t step)
{
    (void)start;
    (void)step;
    *view = *t;
    view->shape[dim] = count;
    view->owner = 0;
    return TN_OK;
}
