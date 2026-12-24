/* Three things to add to a matrix: a row, a column and a number. */
#include "check.h"
#include "ops.h"

static void show(const char *title, const tn_tensor *a,
                 const tn_tensor *b)
{
    tn_tensor out, view;
    MUST(tn_create(&out, TN_F32, 2, a->shape));
    MUST(tn_broadcast(&view, b, 2, a->shape));
    MUST(tn_apply(&out, TN_ADD, a, b));
    printf("%s: strides %td and %td\n", title, view.stride[0],
           view.stride[1]);
    tn_print(&out);
    tn_free(&out);
}

int main(void)
{
    tn_tensor a, row, column, number;
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ 2, 3 }));
    MUST(tn_create(&row, TN_F32, 1, (size_t[]){ 3 }));
    MUST(tn_create(&column, TN_F32, 2, (size_t[]){ 2, 1 }));
    MUST(tn_create(&number, TN_F32, 1, (size_t[]){ 1 }));
    MUST(tn_fill(&a, 0.0f));
    for (int i = 0; i < 3; i++)
        tn_f32(&row)[i] = (float)(i + 1);
    for (int i = 0; i < 2; i++)
        tn_f32(&column)[i] = (float)(10 * i + 10);
    *tn_f32(&number) = 7.0f;
    show("a row of 3", &a, &row);
    puts("");
    show("a column of 2", &a, &column);
    puts("");
    show("a single number", &a, &number);
    tn_free(&a);
    tn_free(&row);
    tn_free(&column);
    tn_free(&number);
    return 0;
}
