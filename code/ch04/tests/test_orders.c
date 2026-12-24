/* The six orders add the same terms to each element of C, in the same
   sequence. So the results have to be equal to the last bit. */
#include "../orders.h"

int main(void)
{
    static const size_t shape[][3] = { /* m, n, k */
        { 1, 1, 1 }, { 0, 3, 2 }, { 3, 0, 2 }, { 3, 2, 0 }, { 1, 9, 4 },
        { 7, 1, 5 }, { 6, 8, 1 }, { 5, 17, 9 }, { 33, 20, 31 },
        { 16, 16, 16 },
    };
    int failures = 0;
    for (size_t s = 0; s < sizeof shape / sizeof shape[0]; s++) {
        size_t m = shape[s][0], n = shape[s][1], k = shape[s][2];
        enum { PAD = 3 };
        tn_tensor a, b, bt, c0, first;
        MUST(tn_create(&a, TN_F32, 2, (size_t[]){ m, k + PAD }));
        MUST(tn_create(&b, TN_F32, 2, (size_t[]){ k, n + PAD }));
        MUST(tn_create(&bt, TN_F32, 2, (size_t[]){ n, k + PAD }));
        MUST(tn_create(&c0, TN_F32, 2, (size_t[]){ m, n + PAD }));
        MUST(tn_create(&first, TN_F32, 2, (size_t[]){ m, n + PAD }));
        MUST(tn_random(&a, 3 * s + 1));
        MUST(tn_random(&b, 3 * s + 2));
        MUST(tn_random(&c0, 3 * s + 3));
        for (size_t p = 0; p < k; p++)
            for (size_t j = 0; j < n; j++)
                *tn_at(&bt, j, p) = *tn_at(&b, p, j);
        size_t bytes = m * (n + PAD) * sizeof(float);
        for (int o = 0; o < WITH_BT; o++) {
            tn_tensor c, *right = o == ORDERS ? &bt : &b;
            MUST(tn_create(&c, TN_F32, 2, (size_t[]){ m, n + PAD }));
            if (bytes > 0)
                memcpy(tn_f32(&c), tn_f32(&c0), bytes);
            orders[o].run(m, n, k, tn_f32(&c), n + PAD, tn_f32(&a),
                          k + PAD, tn_f32(right),
                          (o == ORDERS ? k : n) + PAD);
            if (o == 0) {
                /* the first order is checked against the exact sums */
                tn_tensor cv = c, c0v = c0, av = a, bv = b;
                cv.shape[1] = c0v.shape[1] = bv.shape[1] = n;
                av.shape[1] = k;
                if (tn_check_matmul(&cv, &c0v, &av, &bv) > 1.0)
                    failures++;
                if (bytes > 0)
                    memcpy(tn_f32(&first), tn_f32(&c), bytes);
            } else if (bytes > 0
                       && memcmp(tn_f32(&first), tn_f32(&c), bytes)) {
                /* the padding is compared too, nobody may write it */
                printf("FAIL %s differs from ijk for %zu x %zu x %zu\n",
                       orders[o].name, m, n, k);
                failures++;
            }
            tn_free(&c);
        }
        tn_free(&a);
        tn_free(&b);
        tn_free(&bt);
        tn_free(&c0);
        tn_free(&first);
    }
    printf("loop orders: %d failures\n", failures);
    return failures != 0;
}
