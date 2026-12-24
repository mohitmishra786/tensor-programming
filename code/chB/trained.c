#include "trained.h"

#include "check.h"
#include "isa.h"

net trained_net(void)
{
    static int label[POINTS];
    tn_tensor x;
    MUST(tn_use_isa(TN_ISA_C)); /* the same digits on every machine */
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ POINTS, SMALL_IN }));
    spiral(&x, label, SMALL_CLASSES, 1);
    net n = net_create(SMALL_IN, SMALL_HIDDEN, SMALL_CLASSES);
    net g = net_create(SMALL_IN, SMALL_HIDDEN, SMALL_CLASSES);
    net speed = net_create(SMALL_IN, SMALL_HIDDEN, SMALL_CLASSES);
    trace t = trace_create(&n, POINTS);
    net_start(&n, 7);
    for (int step = 0; step < 2000; step++) {
        forward(&n, &x, label, &t);
        backward(&n, &x, label, &t, &g);
        net_scale(&speed, 0.9f);
        net_add(&speed, 1.0f, &g);
        net_add(&n, -0.1f, &speed);
    }
    trace_free(&t);
    net_free(&speed);
    net_free(&g);
    tn_free(&x);
    return n;
}

void new_points(tn_tensor *x, int *label)
{
    spiral(x, label, SMALL_CLASSES, 2);
}

// ANCHOR: factor
factor factor_from(double x)
{
    int exponent;
    double part = frexp(x, &exponent); /* x = part * 2^exponent */
    MUST(exponent >= -31 && exponent <= 29 ? TN_OK : TN_ERR_ARG);
    int64_t m = llround(ldexp(part, 31)); /* part is 0.5 to 1 */
    if (m > INT32_MAX) {
        m /= 2;
        exponent++;
    }
    return (factor){ (int32_t)m, 31 - exponent };
}
// ANCHOR_END: factor

int16_t to_q11(double x)
{
    return (int16_t)fmax(-32768.0, fmin(32767.0, round(x * 2048.0)));
}

/* Quantizes w and returns the scale. */
static double weights(int8_t *q, const tn_tensor *w)
{
    double largest = 0.0;
    for (size_t i = 0; i < tn_count(w); i++)
        largest = fmax(largest, fabs((double)tn_f32(w)[i]));
    double unit = largest / 127.0;
    for (size_t i = 0; i < tn_count(w); i++)
        q[i] = (int8_t)lround((double)tn_f32(w)[i] / unit);
    return unit;
}

// ANCHOR: from
void small_from(small_net *s, const net *n)
{
    double unit1 = weights(&s->w1[0][0], &n->w1);
    double unit2 = weights(&s->w2[0][0], &n->w2);
    /* A bias is added to a sum, so it needs the unit of the sum. */
    for (int i = 0; i < SMALL_HIDDEN; i++)
        s->b1[i] = (int32_t)lround((double)tn_f32(&n->b1)[i]
                                   * 2048.0 / unit1);
    for (int c = 0; c < SMALL_CLASSES; c++)
        s->b2[c] = (int32_t)lround((double)tn_f32(&n->b2)[c]
                                   * 2048.0 / unit2);
    for (int i = 0; i <= SMALL_CELLS; i++) {
        double z = i / 16.0 - 8.0;
        s->silu[i] = to_q11(z / (1.0 + exp(-z)));
    }
    s->to_z = factor_from(unit1);
}
// ANCHOR_END: from
