/* One layer straight from the formulas: in double precision, with loops
   over single numbers, and without a cache. The tests compare the
   library with it. */
#ifndef CH12_PLAIN_H
#define CH12_PLAIN_H

#include "random_layer.h"

/* out[t][i] += the sum over j of x[t][j] * w[i][j] */
static inline void plain_product(double *out, const double *x,
                                 const tn_tensor *w, size_t rows)
{
    size_t n = w->shape[0], k = w->shape[1];
    for (size_t t = 0; t < rows; t++)
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < k; j++)
                out[t * n + i] += x[t * k + j]
                                  * (double)*tn_at(w, i, j);
}

static inline double *plain_zeros(size_t n)
{
    double *p = calloc(n, sizeof *p);
    if (p == NULL)
        exit(1);
    return p;
}

static inline double *plain_norm(const double *x, size_t rows, size_t n)
{
    double *y = plain_zeros(rows * n);
    for (size_t t = 0; t < rows; t++) {
        double sum = 0.0;
        for (size_t i = 0; i < n; i++)
            sum += x[t * n + i] * x[t * n + i];
        for (size_t i = 0; i < n; i++)
            y[t * n + i] = x[t * n + i]
                           / sqrt(sum / (double)n + (double)1e-5f);
    }
    return y;
}

static inline void plain_rotate(double *x, size_t pos, size_t size)
{
    for (size_t i = 0; i < size; i += 2) {
        double angle = (double)pos
                       / pow(10000.0, (double)i / (double)size);
        double a = x[i], b = x[i + 1];
        x[i] = a * cos(angle) - b * sin(angle);
        x[i + 1] = a * sin(angle) + b * cos(angle);
    }
}

/* ahead = 0 is right: token t sees the tokens 0 to t. With 1 it also
   sees the next one. */
static inline void plain_attention(const tn_config *c,
                                   const tn_layer *w, const double *x,
                                   size_t rows, size_t ahead,
                                   double *out)
{
    size_t size = c->dim / c->heads, step = c->kv_heads * size;
    size_t share = c->heads / c->kv_heads;
    double *q = plain_zeros(rows * c->dim);
    double *k = plain_zeros(rows * step), *v = plain_zeros(rows * step);
    double *sum = plain_zeros(rows * c->dim), *a = plain_zeros(rows);
    plain_product(q, x, &w->q.f32, rows);
    plain_product(k, x, &w->k.f32, rows);
    plain_product(v, x, &w->v.f32, rows);
    for (size_t t = 0; t < rows; t++) {
        for (size_t h = 0; h < c->heads; h++)
            plain_rotate(q + t * c->dim + h * size, t, size);
        for (size_t h = 0; h < c->kv_heads; h++)
            plain_rotate(k + t * step + h * size, t, size);
    }
    for (size_t t = 0; t < rows; t++)
        for (size_t h = 0; h < c->heads; h++) {
            size_t from = h / share * size, i;
            size_t n = t + 1 + ahead < rows ? t + 1 + ahead : rows;
            double all = 0.0;
            for (size_t j = 0; j < n; j++) {
                double s = 0.0;
                for (i = 0; i < size; i++)
                    s += q[t * c->dim + h * size + i]
                         * k[j * step + from + i];
                a[j] = exp(s / sqrt((double)size));
                all += a[j];
            }
            for (size_t j = 0; j < n; j++)
                for (i = 0; i < size; i++)
                    sum[t * c->dim + h * size + i]
                        += a[j] / all * v[j * step + from + i];
        }
    plain_product(out, sum, &w->o.f32, rows);
    free(q);
    free(k);
    free(v);
    free(sum);
    free(a);
}

static inline void plain_layer(const tn_config *c, const tn_layer *w,
                               double *x, size_t rows, size_t ahead)
{
    double *n = plain_norm(x, rows, c->dim);
    plain_attention(c, w, n, rows, ahead, x);
    free(n);
    n = plain_norm(x, rows, c->dim);
    double *h = plain_zeros(rows * c->hidden);
    double *g = plain_zeros(rows * c->hidden);
    plain_product(h, n, &w->up.f32, rows);
    plain_product(g, n, &w->gate.f32, rows);
    for (size_t i = 0; i < rows * c->hidden; i++)
        h[i] = h[i] / (1.0 + exp(-h[i])) * g[i];
    plain_product(x, h, &w->down.f32, rows);
    free(n);
    free(h);
    free(g);
}

#endif
