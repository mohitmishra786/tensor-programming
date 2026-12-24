/* Six matrices, one buffer. */
#include <stdio.h>

#include "check.h"

static void show(const char *name, const tn_tensor *t,
                 const tn_tensor *base)
{
    printf("\n%s: shape", name);
    for (int d = 0; d < t->ndim; d++)
        printf(" %zu", t->shape[d]);
    printf(", stride");
    for (int d = 0; d < t->ndim; d++)
        printf(" %td", t->stride[d]);
    printf(", start %td\n", tn_f32(t) - tn_f32(base));
    tn_print(t);
}

int main(void)
{
    tn_tensor a, v, w;
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ 3, 4 }));
    for (int i = 0; i < 12; i++)
        tn_f32(&a)[i] = (float)i;
    MUST(tn_reshape(&v, &a, 1, (size_t[]){ 12 }));
    puts("in memory:");
    tn_print(&v);
    show("a", &a, &a);

    // ANCHOR: views
    MUST(tn_transpose(&v, &a, 0, 1));
    show("transposed", &v, &a);

    MUST(tn_slice(&v, &a, 0, 1, 2, 1)); /* rows 1 and 2 */
    MUST(tn_slice(&w, &v, 1, 1, 2, 1)); /* columns 1 and 2 */
    show("a corner", &w, &a);

    MUST(tn_slice(&v, &a, 1, 3, 2, -2)); /* columns 3 and 1 */
    show("two columns, backwards", &v, &a);

    MUST(tn_reshape(&v, &a, 2, (size_t[]){ 2, 6 }));
    show("two rows of six", &v, &a);

    MUST(tn_reshape(&v, &a, 3, (size_t[]){ 3, 2, 2 }));
    show("three blocks", &v, &a);
    // ANCHOR_END: views
    tn_free(&a);
    return 0;
}
