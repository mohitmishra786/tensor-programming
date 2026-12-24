/* Start with zeros, or take steps that are too long. */
#include "../net.h"
#include "check.h"
#include "isa.h"

enum { POINTS = 300 };

static void run(const char *what, float step, int zeros,
                const tn_tensor *x, const int *label)
{
    net n = net_create(2, 32, 3), g = net_create(2, 32, 3);
    trace t = trace_create(&n, POINTS);
    if (!zeros)
        net_start(&n, 7);
    printf("%-24s", what);
    for (int i = 0; i <= 1000; i++) {
        double loss = forward(&n, x, label, &t);
        if (i == 0 || i == 10 || i == 100 || i == 1000)
            printf("%9.3g", loss);
        backward(&n, x, label, &t, &g);
        net_add(&n, -step, &g);
    }
    puts("");
    trace_free(&t);
    net_free(&g);
    net_free(&n);
}

int main(void)
{
    static int label[POINTS];
    tn_tensor x;
    MUST(tn_use_isa(TN_ISA_C));
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ POINTS, 2 }));
    spiral(&x, label, 3, 1);
    puts("loss after step                 0       10      100"
         "     1000");
    run("steps of 0.01", 0.01f, 0, &x, label);
    run("steps of 1", 1.0f, 0, &x, label);
    run("steps of 100", 100.0f, 0, &x, label);
    run("steps of 1, from zeros", 1.0f, 1, &x, label);
    tn_free(&x);
    return 0;
}
