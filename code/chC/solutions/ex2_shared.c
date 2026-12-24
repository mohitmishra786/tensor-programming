/* Solution C.2.
 *
 * Each use of a weight has a gradient of its own, and the gradient of
 * the weight is their sum. The use in y gives e[i] * h[j] for every
 * row. The use in h gives transpose(w) * e, and only for the row of the
 * token.
 *
 * The common wrong answer writes the second part over the first one
 * with =. Then the row of the token has only half of its gradient, and
 * all other rows are right.
 */
#include "tensor.h"

void shared_gradient(const tn_tensor *w, size_t token, const float *e,
                     tn_tensor *g);

// ANCHOR: solution
void shared_gradient(const tn_tensor *w, size_t token, const float *e,
                     tn_tensor *g)
{
    for (size_t i = 0; i < w->shape[0]; i++)
        for (size_t j = 0; j < w->shape[1]; j++)
            *tn_at(g, i, j) = e[i] * *tn_at(w, token, j);
    for (size_t i = 0; i < w->shape[0]; i++)
        for (size_t j = 0; j < w->shape[1]; j++)
            *tn_at(g, token, j) += e[i] * *tn_at(w, i, j);
}
// ANCHOR_END: solution
