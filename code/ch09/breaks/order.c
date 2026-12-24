/* The wrong storage order, for square matrices. Nothing complains, and
   the result is B * A. */
#include "../blas.h"
#include "check.h"

// ANCHOR: order
static void product(const char *title, enum CBLAS_ORDER order,
                    const float *a, const float *b)
{
    float c[4];
    cblas_sgemm(order, CblasNoTrans, CblasNoTrans, 2, 2, 2,
                1.0f, a, 2, b, 2, 0.0f, c, 2);
    printf("%-26s%3.0f %3.0f\n%26s%3.0f %3.0f\n", title, c[0], c[1], "",
           c[2], c[3]);
}
// ANCHOR_END: order

int main(void)
{
    static const float a[] = { 1, 2, 3, 4 }, b[] = { 0, 1, 1, 1 };
    product("A * B, CblasRowMajor", CblasRowMajor, a, b);
    product("A * B, CblasColMajor", CblasColMajor, a, b);
    product("B * A, CblasRowMajor", CblasRowMajor, b, a);
    return 0;
}
