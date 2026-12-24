/* Exercise 9.1. A switch between our product and the library's.
 *
 * choose_product(name) returns a function:
 *     "blas"               the product of the BLAS library
 *     "ours", "" or NULL   tn_matmul
 *     anything else        NULL, so that a typing mistake is noticed
 * A program can then call choose_product(getenv("TN_BACKEND")).
 *     make exercise CH=09 N=1
 * The starter always returns our product.
 */
#include "../backend.h"
#include "../blas.h"
#include "matmul.h"

static tn_status ours(tn_tensor *c, const tn_tensor *a,
                      const tn_tensor *b)
{
    return tn_matmul(c, a, b, NULL);
}

tn_product *choose_product(const char *name)
{
    (void)name;
    return ours;
}
