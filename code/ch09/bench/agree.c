/* How far do our product and that of the library agree, and which one
   is closer to the exact result? */
#include "../blas.h"
#include "check.h"
#include "matmul.h"

/* The part of the elements that have the same bits. */
static double same(const tn_tensor *x, const tn_tensor *y)
{
    size_t count = tn_count(x), equal = 0;
    for (size_t i = 0; i < count; i++)
        equal += tn_f32(x)[i] == tn_f32(y)[i];
    return (double)equal / (double)count;
}

static void compare(size_t n)
{
    tn_tensor a, b, zero, ours, one, all;
    size_t shape[] = { n, n };
    tn_tensor *each[] = { &a, &b, &zero, &ours, &one, &all };
    for (int i = 0; i < 6; i++) {
        MUST(tn_create(each[i], TN_F32, 2, shape));
        if (i < 2)
            MUST(tn_random(each[i], (uint64_t)i + 1));
        else
            MUST(tn_fill(each[i], 0.0f));
    }
    MUST(tn_matmul(&ours, &a, &b, NULL));
    blas_use_threads(0);
    MUST(blas_matmul(&one, &a, &b));
    blas_use_threads(1);
    MUST(blas_matmul(&all, &a, &b));
    printf("%zu,%.4f,%.4f,%.4f,%.4f\n", n, same(&ours, &one),
           same(&one, &all), tn_check_matmul(&ours, &zero, &a, &b),
           tn_check_matmul(&one, &zero, &a, &b));
    fflush(stdout);
    for (int i = 0; i < 6; i++)
        tn_free(each[i]);
}

int main(void)
{
    printf("# blas: %s\n", blas_describe());
    puts("n,same_as_ours,same_with_all_threads,our_error,its_error");
    compare(10);
    compare(100);
    compare(500);
    compare(1000);
    return 0;
}
