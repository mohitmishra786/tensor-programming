/* Solution 2.2.
 *
 * A stride can only be wrong where it differs from the number that was
 * used in its place. A new 4 x 4 tensor has strides 4 and 1, the row
 * stride equals the number of columns, and rows equal columns. So
 * almost any mix-up gives the right answer.
 *
 * This test uses two sizes that differ, and cuts source and destination
 * out of larger tensors. All eight numbers involved are then different
 * or play a different role. It also looks at the elements around the
 * destination, because a copy may write too much.
 *
 * The common wrong answer changes only the shape, to 3 x 5. That still
 * accepts a copy that takes the number of columns for the row stride.
 */
#include "check.h"

typedef void (*copy_fn)(tn_tensor *dst, const tn_tensor *src);

int copy_is_right(copy_fn copy);

/* Rows 1, 3, 5 and columns 1, 4, 7, 10, 13 of a 9 x 17 tensor. */
static tn_tensor inner(tn_tensor *whole, ptrdiff_t row_step,
                       ptrdiff_t col_step, float value)
{
    tn_tensor v;
    MUST(tn_create(whole, TN_F32, 2, (size_t[]){ 9, 17 }));
    MUST(tn_fill(whole, value));
    MUST(tn_slice(&v, whole, 0, 1, 3, row_step));
    MUST(tn_slice(&v, &v, 1, 1, 5, col_step));
    return v;
}

int copy_is_right(copy_fn copy)
{
    tn_tensor all_src, all_dst;
    tn_tensor src = inner(&all_src, 2, 3, 0.0f);
    tn_tensor dst = inner(&all_dst, 3, 2, -1.0f);
    MUST(tn_random(&all_src, 1));
    copy(&dst, &src);
    int right = 1;
    for (size_t i = 0; i < 3; i++)
        for (size_t j = 0; j < 5; j++) {
            right &= *tn_at(&dst, i, j) == *tn_at(&src, i, j);
            *tn_at(&dst, i, j) = -1.0f;
        }
    /* only the elements of dst may have changed */
    for (size_t i = 0; i < 9; i++)
        for (size_t j = 0; j < 17; j++)
            right &= *tn_at(&all_dst, i, j) == -1.0f;
    tn_free(&all_src);
    tn_free(&all_dst);
    return right;
}
