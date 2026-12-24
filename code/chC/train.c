/* Train the network on 300 points and test it on 300 others.
   Usage: train [map], to print the points and a map for the figure */
#include "check.h"
#include "isa.h"
#include "net.h"

enum { POINTS = 300, CLASSES = 3, HIDDEN = 32, STEPS = 2000 };

/* The points, and the class that the network gives to each cell of a
   grid from -1.2 to 1.2 */
static void print_map(const net *n, const tn_tensor *x,
                      const int *label)
{
    enum { CELLS = 60 };
    static const int none[CELLS];
    const float cell = 2.4f / CELLS;
    tn_tensor row;
    MUST(tn_create(&row, TN_F32, 2, (size_t[]){ CELLS, 2 }));
    trace t = trace_create(n, CELLS);
    for (size_t i = 0; i < POINTS; i++)
        printf("point %.3f %.3f %d\n", (double)*tn_at(x, i, 0),
               (double)*tn_at(x, i, 1), label[i]);
    for (size_t r = 0; r < CELLS; r++) {
        for (size_t c = 0; c < CELLS; c++) {
            *tn_at(&row, c, 0) = cell * ((float)c + 0.5f) - 1.2f;
            *tn_at(&row, c, 1) = 1.2f - cell * ((float)r + 0.5f);
        }
        forward(n, &row, none, &t);
        for (size_t c = 0; c < CELLS; c++) {
            const float *p = tn_at(&t.p, c, 0);
            int best = p[1] > p[0];
            putchar('0' + (p[2] > p[best] ? 2 : best));
        }
        puts("");
    }
    trace_free(&t);
    tn_free(&row);
}

int main(int argc, char **argv)
{
    (void)argv;
    static int label[POINTS], test_label[POINTS];
    tn_tensor x, test;
    MUST(tn_use_isa(TN_ISA_C)); /* the same digits on every machine */
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ POINTS, 2 }));
    MUST(tn_create(&test, TN_F32, 2, (size_t[]){ POINTS, 2 }));
    spiral(&x, label, CLASSES, 1);
    spiral(&test, test_label, CLASSES, 2);
    net n = net_create(2, HIDDEN, CLASSES);
    net g = net_create(2, HIDDEN, CLASSES);
    net speed = net_create(2, HIDDEN, CLASSES);
    trace t = trace_create(&n, POINTS);
    net_start(&n, 7);
    if (argc < 2)
        puts("step    loss   right   right, new points");
    // ANCHOR: loop
    for (int step = 0; step <= STEPS; step++) {
        double loss = forward(&n, &x, label, &t);
        double right = accuracy(&t, label);
        backward(&n, &x, label, &t, &g);
        if (step % 250 == 0 && argc < 2) {
            forward(&n, &test, test_label, &t);
            printf("%4d %7.3f %6.1f%% %10.1f%%\n", step, loss,
                   100.0 * right, 100.0 * accuracy(&t, test_label));
        }
        if (step == STEPS)
            break; /* the last line of the table is the result */
        net_scale(&speed, 0.9f);
        net_add(&speed, 1.0f, &g);
        net_add(&n, -0.1f, &speed);
    }
    // ANCHOR_END: loop
    if (argc > 1)
        print_map(&n, &x, label);
    trace_free(&t);
    net_free(&speed);
    net_free(&g);
    net_free(&n);
    tn_free(&x);
    tn_free(&test);
    return 0;
}
