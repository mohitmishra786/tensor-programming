/* Exercise 9.2. The library and a transposed view.
 *
 * tn_transpose exchanges the two strides. Neighbours in a row are then
 * far apart, and blas_matmul returns TN_ERR_STRIDE. Yet the library can
 * read such a matrix. It has the arguments TransA and TransB for it.
 *
 * Complete blas_matmul_any. A and B may each be stored by rows
 * (stride[1] is 1) or be the transpose of such a matrix (stride[0] is
 * 1). C is always stored by rows. No element may be copied.
 *     make exercise CH=09 N=2
 * The starter knows only matrices that are stored by rows.
 */
#include "../blas.h"

tn_status blas_matmul_any(tn_tensor *c, const tn_tensor *a,
                          const tn_tensor *b);

tn_status blas_matmul_any(tn_tensor *c, const tn_tensor *a,
                          const tn_tensor *b)
{
    return blas_matmul(c, a, b);
}
