/* Writing into a view that repeats one row. */
#include "check.h"
#include "ops.h"

int main(void)
{
    // ANCHOR: write
    tn_tensor row, view;
    MUST(tn_create(&row, TN_F32, 2, (size_t[]){ 1, 4 }));
    MUST(tn_broadcast(&view, &row, 2, (size_t[]){ 3, 4 }));
    for (size_t i = 0; i < 3; i++)
        for (size_t j = 0; j < 4; j++)
            *tn_at(&view, i, j) = (float)(10 * i + j);
    // ANCHOR_END: write
    tn_print(&view);
    printf("\ntn_apply: %s\n",
           tn_strerror(tn_apply(&view, TN_ADD, &row, &row)));
    tn_free(&row);
    return 0;
}
