/* Exercise 1.2. Is this tensor one unbroken run of memory?
 *
 * Return 1 if the elements, in row-major order, lie one after another
 * with no gap, so that a single loop over tn_count(t) floats visits
 * them all in order. Return 0 otherwise.
 *     make exercise CH=01 N=2
 * The version below looks at the last stride only, and fails.
 */
#include "tensor.h"

int is_contiguous(const tn_tensor *t);

int is_contiguous(const tn_tensor *t)
{
    return t->stride[t->ndim - 1] == 1;
}
