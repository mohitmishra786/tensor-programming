/* Exercise 2.2. Write the test that catches a wrong stride.
 *
 * `copy` should copy every element of src into dst. The tensors have two
 * dimensions and any strides. Some versions of `copy` use the strides
 * wrongly. Return 1 if the version you are given is right, 0 if not.
 *     make exercise CH=02 N=2
 * The test below looks reasonable, and it accepts every wrong version.
 */
#include "check.h"

typedef void (*copy_fn)(tn_tensor *dst, const tn_tensor *src);

int copy_is_right(copy_fn copy);

int copy_is_right(copy_fn copy)
{
    tn_tensor src, dst;
    int right = 1;
    MUST(tn_create(&src, TN_F32, 2, (size_t[]){ 4, 4 }));
    MUST(tn_create(&dst, TN_F32, 2, (size_t[]){ 4, 4 }));
    MUST(tn_random(&src, 1));
    copy(&dst, &src);
    for (size_t i = 0; i < 4; i++)
        for (size_t j = 0; j < 4; j++)
            right &= *tn_at(&dst, i, j) == *tn_at(&src, i, j);
    tn_free(&src);
    tn_free(&dst);
    return right;
}
