/* The largest of 100 attention weights, with and without the division
   by the square root of the size. */
#include "nn.h"
#include "random_layer.h"
#include "vec.h"

int main(void)
{
    enum { N = 100, RUNS = 50 };
    puts("size   largest weight   largest weight");
    puts("       without scale    with scale");
    for (size_t size = 4; size <= 1024; size *= 4) {
        double most[2] = { 0.0, 0.0 };
        /* numbers with a mean square of 1 */
        tn_tensor q = random_matrix(RUNS, size, sqrtf(3.0f), size);
        tn_tensor k = random_matrix(N, size, sqrtf(3.0f), size + 1);
        for (size_t r = 0; r < RUNS; r++)
            for (int scaled = 0; scaled < 2; scaled++) {
                float a[N], top = 0.0f;
                float scale = scaled ? 1.0f / sqrtf((float)size) : 1.0f;
                for (size_t j = 0; j < N; j++)
                    a[j] = scale * tn_dot(tn_at(&q, r, 0),
                                          tn_at(&k, j, 0), size);
                tn_softmax(a, N);
                for (size_t j = 0; j < N; j++)
                    top = fmaxf(top, a[j]);
                most[scaled] += (double)top / RUNS;
            }
        printf("%4zu %12.2f %16.2f\n", size, most[0], most[1]);
        tn_free(&q);
        tn_free(&k);
    }
    return 0;
}
