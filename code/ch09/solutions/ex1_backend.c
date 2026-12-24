/* Solution 9.1.
 *
 * Both products have the same type, so one pointer can hold either, and
 * the caller does not change. The choice costs one indirect call, which
 * is nothing next to a product.
 *
 * The common wrong answer falls back to our product for an unknown
 * name. Then TN_BACKEND=openblas runs our code, and the comparison that
 * someone writes down compares it with itself.
 */
#include "../backend.h"
#include "../blas.h"
#include "matmul.h"

#include <string.h>

static tn_status ours(tn_tensor *c, const tn_tensor *a,
                      const tn_tensor *b)
{
    return tn_matmul(c, a, b, NULL);
}

// ANCHOR: choose
tn_product *choose_product(const char *name)
{
    if (name == NULL || name[0] == '\0' || strcmp(name, "ours") == 0)
        return ours;
    if (strcmp(name, "blas") == 0)
        return blas_matmul;
    return NULL;
}
// ANCHOR_END: choose
