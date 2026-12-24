/* Solution 4.1.
 *
 * A loop moves through a matrix with the stride of its index, and stands
 * still in the matrix that does not have the index. A step of 4s bytes
 * needs a new line every 64 / 4s steps, and never more than one line per
 * step.
 *
 * For matrices stored by columns the answer is i, the mirror image of
 * the answer for rows. That is the order in which Fortran programs run
 * their inner loop.
 *
 * The common wrong answer forgets the limit of one line per step, or
 * picks the loop by name and not by the strides.
 */
#include "tensor.h"

double lines_per_step(char loop, const tn_tensor *c, const tn_tensor *a,
                      const tn_tensor *b);
char best_inner_loop(const tn_tensor *c, const tn_tensor *a,
                     const tn_tensor *b);

static double lines(ptrdiff_t stride)
{
    double bytes = 4.0 * (double)(stride < 0 ? -stride : stride);
    return bytes < 64.0 ? bytes / 64.0 : 1.0;
}

double lines_per_step(char loop, const tn_tensor *c, const tn_tensor *a,
                      const tn_tensor *b)
{
    switch (loop) {
    case 'i':
        return lines(c->stride[0]) + lines(a->stride[0]);
    case 'j':
        return lines(c->stride[1]) + lines(b->stride[1]);
    default:
        return lines(a->stride[1]) + lines(b->stride[0]);
    }
}

char best_inner_loop(const tn_tensor *c, const tn_tensor *a,
                     const tn_tensor *b)
{
    static const char loops[3] = { 'i', 'j', 'p' };
    char best = 'i';
    for (int l = 1; l < 3; l++)
        if (lines_per_step(loops[l], c, a, b)
            < lines_per_step(best, c, a, b))
            best = loops[l];
    return best;
}
