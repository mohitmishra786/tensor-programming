/* Where the rows of a 3 x 10 matrix start, with and without padding. */
#include <stdio.h>

#include "check.h"

static void show(const char *name, const tn_tensor *m)
{
    printf("%s: stride %td %td\n", name, m->stride[0], m->stride[1]);
    for (size_t i = 0; i < m->shape[0]; i++) {
        size_t first = (size_t)((char *)tn_at(m, i, 0)
                                - (char *)m->data);
        size_t last = first + m->shape[1] * sizeof(float) - 1;
        printf("  row %zu: bytes %3zu to %3zu, cache lines", i, first,
               last);
        for (size_t line = first / 64; line <= last / 64; line++)
            printf(" %zu", line);
        putchar('\n');
    }
}

int main(void)
{
    tn_tensor dense, wide, padded;
    MUST(tn_create(&dense, TN_F32, 2, (size_t[]){ 3, 10 }));
    show("dense", &dense);
    // ANCHOR: pad
    size_t floats_per_line = TN_ALIGN / sizeof(float);
    size_t width = (10 + floats_per_line - 1) / floats_per_line
                   * floats_per_line;
    MUST(tn_create(&wide, TN_F32, 2, (size_t[]){ 3, width }));
    MUST(tn_slice(&padded, &wide, 1, 0, 10, 1));
    // ANCHOR_END: pad
    putchar('\n');
    show("padded", &padded);
    tn_free(&dense);
    tn_free(&wide);
    return 0;
}
