/* Solution 12.2.
 *
 * Row t belongs to the token at position pos + t. It may use itself and
 * everything before it, which are the columns 0 to pos + t.
 *
 * With pos = 0 the starter does the same, so a test that runs the whole
 * text in one piece passes. The error appears with the first token
 * after the prompt, which then sees only the first word of the text.
 * The common wrong answer starts at pos + t, so that a token does not
 * see itself. The first token of all then has no score left, and the
 * softmax divides 0 by 0.
 */
#include "tensor.h"

#include <math.h>

void mask(tn_tensor *score, size_t pos);

// ANCHOR: solution
void mask(tn_tensor *score, size_t pos)
{
    for (size_t t = 0; t < score->shape[0]; t++)
        for (size_t j = pos + t + 1; j < score->shape[1]; j++)
            *tn_at(score, t, j) = -INFINITY;
}
// ANCHOR_END: solution
