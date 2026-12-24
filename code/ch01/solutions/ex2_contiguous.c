/* Solution 1.2.
 *
 * Walk from the last dimension to the first. The stride of a dimension
 * must equal the number of elements in all dimensions after it.
 *
 * The common wrong answer applies this rule to dimensions of size 1 as
 * well. Such a dimension is never stepped through, so its stride can be
 * anything. Four columns of one row of a wider matrix are contiguous. An
 * empty tensor has no elements that could be apart.
 */
#include "tensor.h"

int is_contiguous(const tn_tensor *t);

int is_contiguous(const tn_tensor *t)
{
    ptrdiff_t expected = 1;
    if (tn_count(t) == 0)
        return 1;
    for (int d = t->ndim - 1; d >= 0; d--) {
        if (t->shape[d] == 1)
            continue;
        if (t->stride[d] != expected)
            return 0;
        expected *= (ptrdiff_t)t->shape[d];
    }
    return 1;
}
