/* Exercise C.2. A matrix that is used twice.
 *
 * In chapter 13 the same matrix turns a token into a row and the last
 * row into logits. This function has the smallest such model:
 *
 *     h = row "token" of w
 *     y[i] = dot product of h and row i of w
 *
 * e has the gradient for y. Set g to the gradient for w.
 *     make exercise CH=C N=2
 * The starter forgets that w was used for h as well.
 */
#include "tensor.h"

void shared_gradient(const tn_tensor *w, size_t token, const float *e,
                     tn_tensor *g);

void shared_gradient(const tn_tensor *w, size_t token, const float *e,
                     tn_tensor *g)
{
    for (size_t i = 0; i < w->shape[0]; i++)
        for (size_t j = 0; j < w->shape[1]; j++)
            *tn_at(g, i, j) = e[i] * *tn_at(w, token, j);
}
