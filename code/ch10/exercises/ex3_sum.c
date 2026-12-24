/* Exercise 10.3. A sum is a broadcast backwards.
 *
 * sum_to(out, a) adds up the elements of a along every dimension in
 * which out has size 1. With a of shape 4 x 5, an out of shape 1 x 5
 * gets the sum of each column, 4 x 1 the sum of each row, and 1 x 1 the
 * sum of all. Both tensors have two dimensions and type f32. Return the
 * status of tn_broadcast if the shapes do not fit.
 *     make exercise CH=10 N=3
 * Hint: view out in the shape of a, and add to the view.
 * The starter only copies, and knows no other shape than that of a.
 */
#include "ops.h"

tn_status sum_to(tn_tensor *out, const tn_tensor *a);

tn_status sum_to(tn_tensor *out, const tn_tensor *a)
{
    for (int d = 0; d < 2; d++)
        if (out->shape[d] != a->shape[d])
            return TN_ERR_SHAPE;
    for (size_t i = 0; i < a->shape[0]; i++)
        for (size_t j = 0; j < a->shape[1]; j++)
            *tn_at(out, i, j) = *tn_at(a, i, j);
    return TN_OK;
}
