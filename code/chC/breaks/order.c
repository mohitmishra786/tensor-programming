/* A mistake that is easy to make: the weights of a layer change before
   they are used for the gradient of the layer below. */
#include "../numeric.h"
#include "isa.h"

int main(void)
{
    enum { POINTS = 30 };
    int label[POINTS];
    tn_tensor x;
    MUST(tn_use_isa(TN_ISA_C));
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ POINTS, 2 }));
    spiral(&x, label, 3, 1);
    net n = net_create(2, 16, 3), g = net_create(2, 16, 3);
    puts("                       error, w1");
    for (int early = 0; early < 2; early++) {
        net_start(&n, 7);
        trace t = trace_create(&n, POINTS);
        forward(&n, &x, label, &t);
        backward(&n, &x, label, &t, &g);
        if (early) {
            net later = net_create(2, 16, 3);
            net_add(&later, 1.0f, &n);
            net_add(&later, -1.0f, &g); /* a step before the end */
            backward(&later, &x, label, &t, &g);
            net_free(&later);
        }
        printf("%-22s %8.1e\n",
               early ? "w2 changed too early" : "right order",
               worst(plain_loss, &n, &n.w1, &g.w1, 0x1p-9f, &x, label));
        trace_free(&t);
    }
    net_free(&n);
    net_free(&g);
    tn_free(&x);
    return 0;
}
