#include "net.h"

#include "check.h"
#include "matmul.h"
#include "nn.h"
#include "ops.h"
#include "vec.h"

static tn_tensor matrix(size_t rows, size_t cols)
{
    tn_tensor t;
    MUST(tn_create(&t, TN_F32, 2, (size_t[]){ rows, cols }));
    MUST(tn_fill(&t, 0.0f));
    return t;
}

net net_create(size_t in, size_t hidden, size_t classes)
{
    return (net){ matrix(hidden, in), matrix(1, hidden),
                  matrix(classes, hidden), matrix(1, classes) };
}

void net_free(net *n)
{
    tn_free(&n->w1);
    tn_free(&n->b1);
    tn_free(&n->w2);
    tn_free(&n->b2);
}

static void scale(tn_tensor *t, float factor)
{
    for (size_t i = 0; i < tn_count(t); i++)
        tn_f32(t)[i] *= factor;
}

void net_scale(net *n, float factor)
{
    scale(&n->w1, factor);
    scale(&n->b1, factor);
    scale(&n->w2, factor);
    scale(&n->b2, factor);
}

// ANCHOR: start
void net_start(net *n, uint64_t seed)
{
    /* numbers from [-1, 1) have a mean square of 1/3 */
    MUST(tn_random(&n->w1, seed));
    MUST(tn_random(&n->w2, seed + 1));
    scale(&n->w1, sqrtf(3.0f / (float)n->w1.shape[1]));
    scale(&n->w2, sqrtf(3.0f / (float)n->w2.shape[1]));
    MUST(tn_fill(&n->b1, 0.0f));
    MUST(tn_fill(&n->b2, 0.0f));
}
// ANCHOR_END: start

static void add(tn_tensor *t, float factor, const tn_tensor *g)
{
    tn_axpy(factor, tn_f32(g), tn_f32(t), tn_count(t));
}

void net_add(net *n, float factor, const net *g)
{
    add(&n->w1, factor, &g->w1);
    add(&n->b1, factor, &g->b1);
    add(&n->w2, factor, &g->w2);
    add(&n->b2, factor, &g->b2);
}

trace trace_create(const net *n, size_t points)
{
    size_t hidden = n->w1.shape[0], classes = n->w2.shape[0];
    return (trace){ matrix(points, hidden), matrix(points, hidden),
                    matrix(points, classes), matrix(points, hidden),
                    matrix(points, classes) };
}

void trace_free(trace *t)
{
    tn_free(&t->h);
    tn_free(&t->slope);
    tn_free(&t->p);
    tn_free(&t->e1);
    tn_free(&t->e2);
}

/* y = x * transpose(w) + b */
static void layer(tn_tensor *y, const tn_tensor *x, const tn_tensor *w,
                  const tn_tensor *b)
{
    MUST(tn_fill(y, 0.0f));
    MUST(tn_apply(y, TN_ADD, y, b)); /* b is broadcast to every row */
    MUST(tn_matmul_rows(y, x, w, 1));
}

// ANCHOR: forward
/* h holds z and becomes silu(z) = z s, with s = 1 / (1 + exp(-z)). The
   slope of silu is s + z s (1 - s). */
static void silu(tn_tensor *h, tn_tensor *slope)
{
    float *z = tn_f32(h), *d = tn_f32(slope);
    size_t n = tn_count(h);
    for (size_t i = 0; i < n; i++)
        d[i] = -z[i];
    tn_exp(d, d, n);
    for (size_t i = 0; i < n; i++) {
        float s = 1.0f / (1.0f + d[i]);
        d[i] = s + z[i] * s * (1.0f - s);
        z[i] *= s;
    }
}

double forward(const net *n, const tn_tensor *x, const int *label,
               trace *t)
{
    double loss = 0.0;
    size_t points = x->shape[0], classes = t->p.shape[1];
    layer(&t->h, x, &n->w1, &n->b1);
    silu(&t->h, &t->slope);
    layer(&t->p, &t->h, &n->w2, &n->b2);
    for (size_t i = 0; i < points; i++) {
        tn_softmax(tn_at(&t->p, i, 0), classes);
        loss -= log((double)*tn_at(&t->p, i, (size_t)label[i]));
    }
    return loss / (double)points;
}
// ANCHOR_END: forward

// ANCHOR: backward
/* gw = transpose(e) * x, and gb = the sum of the rows of e */
static void layer_gradient(const tn_tensor *e, const tn_tensor *x,
                           tn_tensor *gw, tn_tensor *gb)
{
    MUST(tn_fill(gw, 0.0f));
    MUST(tn_fill(gb, 0.0f));
    for (size_t i = 0; i < e->shape[0]; i++) {
        for (size_t j = 0; j < e->shape[1]; j++)
            tn_axpy(*tn_at(e, i, j), tn_at(x, i, 0), tn_at(gw, j, 0),
                    x->shape[1]);
        tn_axpy(1.0f, tn_at(e, i, 0), tn_f32(gb), e->shape[1]);
    }
}

void backward(const net *n, const tn_tensor *x, const int *label,
              trace *t, net *g)
{
    size_t points = x->shape[0];
    memcpy(t->e2.data, t->p.data, tn_count(&t->p) * sizeof(float));
    for (size_t i = 0; i < points; i++)
        *tn_at(&t->e2, i, (size_t)label[i]) -= 1.0f;
    scale(&t->e2, 1.0f / (float)points);
    layer_gradient(&t->e2, &t->h, &g->w2, &g->b2);
    /* back through w2, then through silu */
    MUST(tn_fill(&t->e1, 0.0f));
    MUST(tn_matmul(&t->e1, &t->e2, &n->w2, NULL));
    MUST(tn_apply(&t->e1, TN_MUL, &t->e1, &t->slope));
    layer_gradient(&t->e1, x, &g->w1, &g->b1);
}
// ANCHOR_END: backward

double accuracy(const trace *t, const int *label)
{
    size_t right = 0, points = t->p.shape[0];
    for (size_t i = 0; i < points; i++) {
        size_t best = 0;
        for (size_t c = 1; c < t->p.shape[1]; c++)
            if (*tn_at(&t->p, i, c) > *tn_at(&t->p, i, best))
                best = c;
        right += best == (size_t)label[i];
    }
    return (double)right / (double)points;
}

void spiral(tn_tensor *x, int *label, size_t classes, uint64_t seed)
{
    size_t points = x->shape[0], arm = points / classes;
    tn_tensor noise = matrix(points, 1);
    MUST(tn_random(&noise, seed));
    for (size_t i = 0; i < points; i++) {
        size_t c = i % classes;
        float r = ((float)(i / classes) + 1.0f) / (float)arm;
        float turn = 4.0f * ((float)c + r)
                     + 0.35f * *tn_at(&noise, i, 0);
        label[i] = (int)c;
        *tn_at(x, i, 0) = r * sinf(turn);
        *tn_at(x, i, 1) = r * cosf(turn);
    }
    tn_free(&noise);
}

// ANCHOR: plain
double plain_loss(const net *n, const tn_tensor *x, const int *label)
{
    double loss = 0.0;
    size_t hidden = n->w1.shape[0], classes = n->w2.shape[0];
    for (size_t i = 0; i < x->shape[0]; i++) {
        double y[16], sum = 0.0;
        for (size_t c = 0; c < classes; c++)
            y[c] = (double)tn_f32(&n->b2)[c];
        for (size_t j = 0; j < hidden; j++) {
            double z = (double)tn_f32(&n->b1)[j];
            for (size_t k = 0; k < x->shape[1]; k++)
                z += (double)*tn_at(x, i, k)
                     * (double)*tn_at(&n->w1, j, k);
            for (size_t c = 0; c < classes; c++)
                y[c] += z / (1.0 + exp(-z))
                        * (double)*tn_at(&n->w2, c, j);
        }
        for (size_t c = 0; c < classes; c++)
            sum += exp(y[c]);
        loss -= y[label[i]] - log(sum);
    }
    return loss / (double)x->shape[0];
}
// ANCHOR_END: plain
