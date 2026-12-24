/* Subtract the mean of each row, from a square matrix. The means have the
   wrong shape at first, and nothing complains. */
#include "check.h"
#include "ops.h"

int main(void)
{
    // ANCHOR: square
    tn_tensor a, means, out;
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ 3, 3 }));
    MUST(tn_create(&out, TN_F32, 2, (size_t[]){ 3, 3 }));
    MUST(tn_create(&means, TN_F32, 1, (size_t[]){ 3 }));
    for (int i = 0; i < 9; i++)
        tn_f32(&a)[i] = (float)(10 * (i / 3) + i % 3);
    for (int i = 0; i < 3; i++)
        tn_f32(&means)[i] = (float)(10 * i + 1);
    MUST(tn_apply(&out, TN_SUB, &a, &means));
    // ANCHOR_END: square
    puts("a =");
    tn_print(&a);
    puts("\nminus means of shape 3 =");
    tn_print(&out);
    tn_tensor column;
    MUST(tn_reshape(&column, &means, 2, (size_t[]){ 3, 1 }));
    MUST(tn_apply(&out, TN_SUB, &a, &column));
    puts("\nminus means of shape 3 x 1 =");
    tn_print(&out);
    tn_free(&a);
    tn_free(&means);
    tn_free(&out);
    return 0;
}
