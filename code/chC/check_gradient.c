/* How well do the slopes agree with the backward pass, for different
   distances h? */
#include "isa.h"
#include "numeric.h"

static double loss_f32(const net *n, const tn_tensor *x,
                       const int *label)
{
    trace t = trace_create(n, x->shape[0]);
    double loss = forward(n, x, label, &t);
    trace_free(&t);
    return loss;
}

int main(void)
{
    enum { POINTS = 30 };
    int label[POINTS];
    tn_tensor x;
    MUST(tn_use_isa(TN_ISA_C)); /* the same digits on every machine */
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ POINTS, 2 }));
    spiral(&x, label, 3, 1);
    net n = net_create(2, 16, 3), g = net_create(2, 16, 3);
    net_start(&n, 7);
    trace t = trace_create(&n, POINTS);
    forward(&n, &x, label, &t);
    backward(&n, &x, label, &t, &g);
    puts("h         loss in f32   loss in double");
    for (int k = 1; k <= 20; k += k < 4 ? 1 : 2) {
        float h = ldexpf(1.0f, -k);
        printf("2^-%-2d %14.1e %16.1e\n", k,
               worst(loss_f32, &n, &n.w1, &g.w1, h, &x, label),
               worst(plain_loss, &n, &n.w1, &g.w1, h, &x, label));
    }
    trace_free(&t);
    net_free(&n);
    net_free(&g);
    tn_free(&x);
    return 0;
}
