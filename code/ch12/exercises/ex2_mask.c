/* Exercise 12.2. The mask with a cache.
 *
 * score has one row for each new token and one column for each token
 * from position 0 on. The new tokens are at the positions pos, pos + 1
 * and so on, so there are pos + rows columns. Set the scores to
 * -INFINITY that a token must not use, and leave the others.
 *     make exercise CH=12 N=2
 * The starter works while the cache is empty.
 */
#include "tensor.h"

#include <math.h>

void mask(tn_tensor *score, size_t pos);

void mask(tn_tensor *score, size_t pos)
{
    (void)pos;
    for (size_t t = 0; t < score->shape[0]; t++)
        for (size_t j = t + 1; j < score->shape[1]; j++)
            *tn_at(score, t, j) = -INFINITY;
}
