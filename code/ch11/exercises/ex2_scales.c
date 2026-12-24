/* Exercise 11.2. One scale for each row, or one for the matrix?
 *
 * A scale for each row costs four bytes per row and a multiplication
 * per result. Return how much it brings: the mean square of the
 * rounding error with one scale for the matrix, divided by the same
 * with a scale for each row. Do not convert anything. A rounding error
 * is spread evenly between -scale/2 and scale/2, and the mean square of
 * that is scale * scale / 12.
 *     make exercise CH=11 N=2
 * Then look at the three matrices in the test, and say for each which
 * scales you would choose.
 */
#include "tensor.h"

double gain_of_row_scales(const tn_tensor *w);

double gain_of_row_scales(const tn_tensor *w)
{
    (void)w;
    return 1.0;
}
