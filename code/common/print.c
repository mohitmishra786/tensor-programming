#include <stdio.h>

#include "tensor.h"

// ANCHOR: print
/* Treat every tensor as four-dimensional, with ones in front. Print the
   last two dimensions as rows and columns. */
void tn_print(const tn_tensor *t)
{
    size_t shape[4] = { 1, 1, 1, 1 };
    ptrdiff_t stride[4] = { 0, 0, 0, 0 };
    for (int d = 0; d < t->ndim; d++) {
        shape[4 - t->ndim + d] = t->shape[d];
        stride[4 - t->ndim + d] = t->stride[d];
    }
    for (size_t a = 0; a < shape[0]; a++)
        for (size_t b = 0; b < shape[1]; b++) {
            if (t->ndim > 2)
                printf("block %zu:\n", a * shape[1] + b);
            const float *block = tn_f32(t) + (ptrdiff_t)a * stride[0]
                                           + (ptrdiff_t)b * stride[1];
            for (size_t i = 0; i < shape[2]; i++) {
                const float *row = block + (ptrdiff_t)i * stride[2];
                for (size_t j = 0; j < shape[3]; j++)
                    printf("%5g", row[(ptrdiff_t)j * stride[3]]);
                putchar('\n');
            }
        }
}
// ANCHOR_END: print
