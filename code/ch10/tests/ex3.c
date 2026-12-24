/* Test for exercise 10.3. */
#include "check.h"

tn_status sum_to(tn_tensor *out, const tn_tensor *a);

int main(void)
{
    enum { M = 4, N = 5 };
    int failures = 0;
    tn_tensor a, out;
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ M, N }));
    for (int i = 0; i < M * N; i++)
        tn_f32(&a)[i] = (float)(i * i % 13);
    for (int way = 0; way < 4; way++) {
        size_t shape[] = { way & 1 ? 1 : M, way & 2 ? 1 : N };
        float want[M][N] = { { 0 } };
        for (size_t i = 0; i < M; i++)
            for (size_t j = 0; j < N; j++)
                want[way & 1 ? 0 : i][way & 2 ? 0 : j] +=
                    *tn_at(&a, i, j);
        MUST(tn_create(&out, TN_F32, 2, shape));
        MUST(tn_fill(&out, 99.0f)); /* must not be part of the sum */
        int bad = sum_to(&out, &a) != TN_OK;
        for (size_t i = 0; i < shape[0]; i++)
            for (size_t j = 0; j < shape[1]; j++)
                bad += *tn_at(&out, i, j) != want[i][j];
        if (bad) {
            printf("FAIL %zu x %zu\n", shape[0], shape[1]);
            failures++;
        }
        tn_free(&out);
    }
    MUST(tn_create(&out, TN_F32, 2, (size_t[]){ 2, N }));
    MUST(tn_fill(&out, 0.0f));
    failures += sum_to(&out, &a) == TN_OK;
    tn_free(&out);
    tn_free(&a);
    printf("exercise 10.3: %d failures\n", failures);
    return failures != 0;
}
