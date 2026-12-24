/* The same product with two kernels. */
#include "check.h"
#include "pack.h"

int main(void)
{
    enum { N = 64 };
    tn_tensor a, b, c[2], zero;
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ N, N }));
    MUST(tn_create(&b, TN_F32, 2, (size_t[]){ N, N }));
    MUST(tn_create(&zero, TN_F32, 2, (size_t[]){ N, N }));
    MUST(tn_random(&a, 1));
    MUST(tn_random(&b, 2));
    MUST(tn_fill(&zero, 0.0f));
    for (int v = 0; v < 2; v++) {
        MUST(tn_create(&c[v], TN_F32, 2, (size_t[]){ N, N }));
        MUST(tn_fill(&c[v], 0.0f));
        MUST(tn_use_isa(v == 0 ? TN_ISA_C : tn_best_isa()));
        MUST(tn_matmul_packed(&c[v], &a, &b, NULL));
    }
    int differ = 0;
    for (int i = 0; i < N * N; i++)
        differ += tn_f32(&c[0])[i] != tn_f32(&c[1])[i];
    printf("%d of %d elements differ\n", differ, N * N);
    for (int v = 0; v < 2; v++) {
        printf("%s kernel: c[0][0] = %.9g, ", v ? "vector" : "plain C",
               *tn_at(&c[v], 0, 0));
        printf("error at most %.3f of the bound\n",
               tn_check_matmul(&c[v], &zero, &a, &b));
        tn_free(&c[v]);
    }
    tn_free(&a);
    tn_free(&b);
    tn_free(&zero);
    return 0;
}
