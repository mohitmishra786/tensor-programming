/* Solution 10.3.
 *
 * The view has a stride of 0 where out has size 1. So all elements of a
 * along that dimension go to the same place, and += adds them up. There
 * is no special case for rows, columns or everything.
 *
 * This is the one time when writing through such a view is right. It
 * must be +=, and the order must not matter. The common wrong answer
 * forgets to clear out before the loop, and so adds to whatever was
 * there.
 */
#include "ops.h"

tn_status sum_to(tn_tensor *out, const tn_tensor *a);

// ANCHOR: sum
tn_status sum_to(tn_tensor *out, const tn_tensor *a)
{
    tn_tensor view;
    tn_status s = tn_broadcast(&view, out, 2, a->shape);
    if (s == TN_OK)
        s = tn_fill(out, 0.0f);
    if (s != TN_OK)
        return s;
    for (size_t i = 0; i < a->shape[0]; i++)
        for (size_t j = 0; j < a->shape[1]; j++)
            *tn_at(&view, i, j) += *tn_at(a, i, j);
    return TN_OK;
}
// ANCHOR_END: sum
