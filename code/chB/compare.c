/* The integer network next to the one in f32 */
#include "check.h"
#include "trained.h"

enum { SIDE = 60 };

static int largest(const trace *t, size_t row)
{
    const float *p = tn_at(&t->p, row, 0);
    int best = p[1] > p[0];
    return p[2] > p[best] ? 2 : best;
}

int main(void)
{
    static int label[SIDE * SIDE];
    static small_net s;
    int16_t h[SMALL_HIDDEN], q[SMALL_IN];
    int32_t y[SMALL_CLASSES];
    int right32 = 0, right8 = 0, same = 0, same_cell = 0;
    double most = 0.0;
    net n = trained_net();
    small_from(&s, &n);

    tn_tensor x, grid;
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ POINTS, SMALL_IN }));
    new_points(&x, label);
    trace t = trace_create(&n, POINTS);
    forward(&n, &x, label, &t);
    for (size_t i = 0; i < POINTS; i++) {
        for (size_t k = 0; k < SMALL_IN; k++)
            q[k] = to_q11((double)*tn_at(&x, i, k));
        int f32 = largest(&t, i), int8 = small_run(&s, q, h, y);
        right32 += f32 == label[i];
        right8 += int8 == label[i];
        same += f32 == int8;
    }
    trace_free(&t);

    /* the cells of the map in appendix C */
    MUST(tn_create(&grid, TN_F32, 2,
                   (size_t[]){ SIDE * SIDE, SMALL_IN }));
    for (size_t i = 0; i < SIDE * SIDE; i++) {
        *tn_at(&grid, i, 0) = ((float)(i % SIDE) - 29.5f) / 25.0f;
        *tn_at(&grid, i, 1) = ((float)(i / SIDE) - 29.5f) / 25.0f;
        label[i] = 0;
    }
    t = trace_create(&n, SIDE * SIDE);
    forward(&n, &grid, label, &t);
    for (size_t i = 0; i < SIDE * SIDE; i++) {
        for (size_t k = 0; k < SMALL_IN; k++)
            q[k] = to_q11((double)*tn_at(&grid, i, k));
        same_cell += largest(&t, i) == small_run(&s, q, h, y);
        for (size_t j = 0; j < SMALL_HIDDEN; j++) {
            double z = (double)tn_f32(&n.b1)[j];
            for (size_t k = 0; k < SMALL_IN; k++)
                z += (double)*tn_at(&grid, i, k)
                     * (double)*tn_at(&n.w1, j, k);
            most = fmax(most, fabs(z));
        }
    }
    printf("new points right with f32          %4d of %d\n", right32,
           POINTS);
    printf("new points right with integers     %4d of %d\n", right8,
           POINTS);
    printf("same class for the new points      %4d of %d\n", same,
           POINTS);
    printf("same class in the cells of the map %4d of %d\n", same_cell,
           SIDE * SIDE);
    printf("largest |z| in the map             %7.2f\n", most);
    double low = 0.0, high = 0.0;
    const tn_tensor *all[] = { &n.w1, &n.b1, &n.w2, &n.b2 };
    for (int w = 0; w < 4; w++)
        for (size_t i = 0; i < tn_count(all[w]); i++) {
            low = fmin(low, (double)tn_f32(all[w])[i]);
            high = fmax(high, (double)tn_f32(all[w])[i]);
        }
    printf("weights and biases        %7.2f to %5.2f\n", low, high);
    printf("factor of the first layer          %7.5f\n",
           ldexp(s.to_z.m, -s.to_z.shift));
    trace_free(&t);
    tn_free(&x);
    tn_free(&grid);
    net_free(&n);
    return 0;
}
