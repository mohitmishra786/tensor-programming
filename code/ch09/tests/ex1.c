/* Test for exercise 9.1. */
#include "../backend.h"
#include "../blas.h"
#include "check.h"

static int product_is_right(tn_product *product)
{
    tn_tensor a, b, before, c;
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ 20, 30 }));
    MUST(tn_create(&b, TN_F32, 2, (size_t[]){ 30, 40 }));
    MUST(tn_create(&before, TN_F32, 2, (size_t[]){ 20, 40 }));
    MUST(tn_create(&c, TN_F32, 2, (size_t[]){ 20, 40 }));
    MUST(tn_random(&a, 1));
    MUST(tn_random(&b, 2));
    MUST(tn_random(&before, 3));
    MUST(tn_random(&c, 3));
    MUST(product(&c, &a, &b));
    int right = tn_check_matmul(&c, &before, &a, &b) <= 1.0;
    tn_free(&a);
    tn_free(&b);
    tn_free(&before);
    tn_free(&c);
    return right;
}

int main(void)
{
    static const struct {
        const char *name;
        int blas, known;
    } cases[] = { { NULL, 0, 1 },   { "", 0, 1 },     { "ours", 0, 1 },
                  { "blas", 1, 1 }, { "bals", 0, 0 }, { "BLAS", 0, 0 },
                  { "our", 0, 0 },  { "blas ", 0, 0 } };
    int failures = 0;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        tn_product *p = choose_product(cases[i].name);
        int good = (p != NULL) == cases[i].known;
        if (p != NULL && good)
            good = (p == blas_matmul) == cases[i].blas
                   && product_is_right(p);
        if (!good) {
            printf("FAIL the name %s\n",
                   cases[i].name ? cases[i].name : "NULL");
            failures++;
        }
    }
    printf("exercise 9.1: %d failures\n", failures);
    return failures != 0;
}
