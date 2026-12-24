/* Solution 11.2.
 *
 * The scale is the largest element divided by 127, so the 127 and the
 * 12 cancel. What remains is the square of the largest element of the
 * matrix over the mean of the squares of the largest element in each
 * row.
 *
 * If all rows have the same size, the gain is close to 1 and one scale
 * is enough. If one row is large, the others gain. If one column is
 * large, every row contains one of its elements, and scales for rows
 * bring nothing. That matrix needs a scale for each column.
 *
 * The common wrong answer takes the mean of the ratios. One row of tiny
 * numbers then promises a huge gain, although its errors were small
 * compared with those of the other rows.
 */
#include "tensor.h"

#include <math.h>

double gain_of_row_scales(const tn_tensor *w);

// ANCHOR: solution
double gain_of_row_scales(const tn_tensor *w)
{
    size_t rows = w->shape[0], cols = w->shape[1];
    double all = 0.0, squares = 0.0;
    for (size_t i = 0; i < rows; i++) {
        double largest = 0.0;
        for (size_t j = 0; j < cols; j++)
            largest = fmax(largest, fabs((double)*tn_at(w, i, j)));
        all = fmax(all, largest);
        squares += largest * largest;
    }
    return all * all / (squares / (double)rows);
}
// ANCHOR_END: solution
