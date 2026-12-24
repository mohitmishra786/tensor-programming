/* One dot product, computed in four ways. */
#include "check.h"
#include "sums.h"

int main(void)
{
    enum { N = 1000 };
    tn_tensor x, y;
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ 1, N }));
    MUST(tn_create(&y, TN_F32, 2, (size_t[]){ 1, N }));
    MUST(tn_random(&x, 1));
    MUST(tn_random(&y, 2));
    const float *a = tn_f32(&x), *b = tn_f32(&y);

    float backwards = 0.0f;
    double exact = 0.0;
    for (size_t i = N; i-- > 0;)
        backwards += a[i] * b[i];
    for (size_t i = 0; i < N; i++)
        exact += (double)a[i] * b[i];
    printf("first to last   %.8f\n", dot_chain(a, b, N));
    printf("last to first   %.8f\n", backwards);
    printf("eight sums      %.8f\n", dot_eight(a, b, N));
    printf("in double       %.8f\n", exact);
    tn_free(&x);
    tn_free(&y);
    return 0;
}
