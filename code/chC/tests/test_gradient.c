/* Every weight of small networks: the backward pass against slopes in
   double precision. */
#include "../numeric.h"
#include "isa.h"

static int test(size_t hidden, size_t classes, size_t points)
{
    int bad = 0, label[64];
    tn_tensor x;
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ points, 2 }));
    spiral(&x, label, classes, points);
    net n = net_create(2, hidden, classes);
    net g = net_create(2, hidden, classes);
    trace t = trace_create(&n, points);
    net_start(&n, hidden);
    double loss = forward(&n, &x, label, &t);
    double exact = plain_loss(&n, &x, label);
    if (!(fabs(loss - exact) <= 1e-5 * exact)) { /* also a NaN */
        printf("FAIL loss %.8f, expected %.8f\n", loss, exact);
        bad++;
    }
    backward(&n, &x, label, &t, &g);
    tn_tensor *w[] = { &n.w1, &n.b1, &n.w2, &n.b2 };
    tn_tensor *d[] = { &g.w1, &g.b1, &g.w2, &g.b2 };
    for (int i = 0; i < 4; i++) {
        double e = worst(plain_loss, &n, w[i], d[i], 0x1p-9f, &x,
                         label);
        if (!(e < 1e-4)) {
            printf("FAIL %zu hidden, %zu classes, tensor %d: %g\n",
                   hidden, classes, i, e);
            bad++;
        }
    }
    trace_free(&t);
    net_free(&n);
    net_free(&g);
    tn_free(&x);
    return bad;
}

int main(void)
{
    int failures = 0;
    for (int isa = 0; isa < 2; isa++) {
        MUST(tn_use_isa(isa ? tn_best_isa() : TN_ISA_C));
        failures += test(1, 2, 4) + test(5, 3, 9) + test(16, 3, 30)
                    + test(32, 7, 49);
    }
    printf("gradients: %d failures\n", failures);
    return failures != 0;
}
