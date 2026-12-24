/* The size of a matrix, computed the obvious way and the checked way. */
#include <stdio.h>
#include <stdlib.h>

#include "tensor.h"

int main(void)
{
    // ANCHOR: bug
    size_t rows = 1048576, cols = 4398046511105; /* 2^20, 2^42 + 1 */
    size_t bytes = rows * cols * sizeof(float);
    float *data = malloc(bytes);
    // ANCHOR_END: bug
    printf("%zu x %zu floats need %zu bytes\n", rows, cols, bytes);
    printf("malloc says %s\n", data ? "yes" : "no");
    free(data);

    tn_tensor t;
    tn_status s = tn_create(&t, TN_F32, 2, (size_t[]){ rows, cols });
    printf("tn_create says %s\n", tn_strerror(s));
    return 0;
}
