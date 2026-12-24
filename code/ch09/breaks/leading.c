/* The distance between rows is not the length of a row. A is a view of
   three columns into rows of five. */
#include "../blas.h"
#include "check.h"

// ANCHOR: call
static void product(const tn_tensor *a, const tn_tensor *b, int lda)
{
    float c[2] = { -1, -1 };
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 2, 1, 3,
                1.0f, tn_f32(a), lda, tn_f32(b), 1, 0.0f, c, 1);
    printf("lda = %d: C = %4.0f %4.0f\n", lda, c[0], c[1]);
}
// ANCHOR_END: call

int main(void)
{
    tn_tensor wide, a, b;
    MUST(tn_create(&wide, TN_F32, 2, (size_t[]){ 2, 5 }));
    MUST(tn_create(&b, TN_F32, 2, (size_t[]){ 3, 1 }));
    for (int i = 0; i < 10; i++)
        tn_f32(&wide)[i] = (float)i;
    MUST(tn_fill(&b, 1.0f));
    MUST(tn_slice(&a, &wide, 1, 0, 3, 1));
    /* the library writes its message to stderr */
    setvbuf(stdout, NULL, _IONBF, 0);
    puts("A =");
    tn_print(&a);
    puts("");
    product(&a, &b, 5);
    product(&a, &b, 3);
    product(&a, &b, 2);
    tn_free(&wide);
    tn_free(&b);
    return 0;
}
