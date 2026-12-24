/* The shapes on the way through one layer, for five tokens. */
#include "random_layer.h"

static void show(const char *name, const tn_tensor *t)
{
    char shape[40] = "", stride[40] = "", part[32];
    for (int d = 0; d < t->ndim; d++) {
        snprintf(part, sizeof part, "%s%zu", d ? " x " : "",
                 t->shape[d]);
        strcat(shape, part);
        snprintf(part, sizeof part, " %td", t->stride[d]);
        strcat(stride, part);
    }
    printf("%-26s%-14s%s\n", name, shape, stride);
}

int main(void)
{
    const tn_config *c = &stories;
    size_t rows = 5, size = c->dim / c->heads;
    tn_tensor x, q, all, one, k;
    puts("                          shape         strides");
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ rows, c->dim }));
    show("x, a row for each token", &x);
    MUST(tn_create(&q, TN_F32, 2, (size_t[]){ rows, c->dim }));
    show("q = x * Wq", &q);
    // ANCHOR: heads
    MUST(tn_reshape(&all, &q, 3, (size_t[]){ rows, c->heads, size }));
    show("cut into heads", &all);
    MUST(tn_transpose(&all, &all, 0, 1));
    show("heads first", &all);
    // ANCHOR_END: heads
    one = all;
    one.ndim = 2;
    one.shape[0] = all.shape[1];
    one.stride[0] = all.stride[1];
    one.shape[1] = all.shape[2];
    one.stride[1] = all.stride[2];
    show("one head", &one);
    MUST(tn_create(&k, TN_F32, 2, (size_t[]){ rows, rows }));
    show("scores of one head", &k);
    tn_free(&x);
    tn_free(&q);
    tn_free(&k);
    return 0;
}
