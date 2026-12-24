/* Which reshapes of a transposed matrix work without a copy? */
#include <stdio.h>

#include "check.h"

static void try(const tn_tensor *t, int ndim, const size_t *shape)
{
    tn_tensor v;
    tn_status s = tn_reshape(&v, t, ndim, shape);
    printf("  to");
    for (int d = 0; d < ndim; d++)
        printf(" %zu", shape[d]);
    printf(": %s", tn_strerror(s));
    for (int d = 0; s == TN_OK && d < ndim; d++)
        printf("%s%td", d ? " " : ", stride ", v.stride[d]);
    putchar('\n');
}

int main(void)
{
    tn_tensor a, t;
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ 3, 4 }));
    MUST(tn_transpose(&t, &a, 0, 1));
    puts("a, shape 3 4, stride 4 1");
    try(&a, 2, (size_t[]){ 2, 6 });
    try(&a, 1, (size_t[]){ 12 });
    puts("\na transposed, shape 4 3, stride 1 4");
    try(&t, 2, (size_t[]){ 2, 6 });
    try(&t, 1, (size_t[]){ 12 });
    try(&t, 3, (size_t[]){ 2, 2, 3 });
    tn_free(&a);
    return 0;
}
