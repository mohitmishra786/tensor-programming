#include "transformer.h"

#include "matmul.h"
#include "nn.h"
#include "vec.h"

#include <math.h>
#include <string.h>

tn_status tn_product(tn_tensor *y, const tn_tensor *x,
                     const tn_weights *w, int threads)
{
    if (w->q8.data.data != NULL)
        return tn_q8_matmul(y, x, &w->q8, threads);
    return tn_matmul_rows(y, x, &w->f32, threads);
}

/* A rows x cols view of a buffer, set to zero. */
static tn_tensor zeros(float *data, size_t rows, size_t cols)
{
    memset(data, 0, rows * cols * sizeof *data);
    return (tn_tensor){ .ndim = 2, .shape = { rows, cols },
                        .stride = { (ptrdiff_t)cols, 1 },
                        .data = data, .dtype = TN_F32 };
}

/* The rows of the cache for one layer, from position pos on. */
static tn_tensor cached(const tn_tensor *cache, size_t layer,
                        size_t pos, size_t rows)
{
    float *start = tn_f32(cache) + (ptrdiff_t)layer * cache->stride[0]
                   + (ptrdiff_t)pos * cache->stride[1];
    return zeros(start, rows, (size_t)cache->stride[1]);
}

// ANCHOR: rotate
void tn_rotate(float *x, const float *turns, size_t n)
{
    for (size_t i = 0; i + 1 < n; i += 2) {
        float c = turns[i], s = turns[i + 1], a = x[i], b = x[i + 1];
        x[i] = a * c - b * s;
        x[i + 1] = a * s + b * c;
    }
}
// ANCHOR_END: rotate

// ANCHOR: turns
/* Pair i of position p turns by p / 10000^(2 i / size). */
static void fill_turns(tn_tensor *turns)
{
    size_t size = turns->shape[1];
    for (size_t p = 0; p < turns->shape[0]; p++)
        for (size_t i = 0; i < size; i += 2) {
            double speed = pow(10000.0, -(double)i / (double)size);
            *tn_at(turns, p, i) = (float)cos((double)p * speed);
            *tn_at(turns, p, i + 1) = (float)sin((double)p * speed);
        }
}
// ANCHOR_END: turns

tn_status tn_state_create(tn_state *s, const tn_config *c)
{
    if (s == NULL || c == NULL || c->heads == 0 || c->kv_heads == 0
        || c->dim % c->heads != 0 || c->heads % c->kv_heads != 0
        || c->dim / c->heads % 2 != 0)
        return TN_ERR_ARG;
    size_t size = c->dim / c->heads, per_token;
    tn_state r = { .config = *c, .product = tn_product };
    /* queries, the normalised rows, the result, twice hidden, scores */
    per_token = 3 * c->dim + 2 * c->hidden + 1;
    tn_status e = tn_create(&r.keys, TN_F32, 4,
                            (size_t[]){ c->layers, c->context,
                                        c->kv_heads, size });
    if (e == TN_OK)
        e = tn_create(&r.values, TN_F32, 4, r.keys.shape);
    if (e == TN_OK)
        e = tn_create(&r.turns, TN_F32, 2,
                      (size_t[]){ c->context, size });
    if (e == TN_OK)
        e = tn_create(&r.tokens, TN_F32, 2,
                      (size_t[]){ c->context, c->dim });
    if (e == TN_OK)
        e = tn_create(&r.scratch, TN_F32, 2,
                      (size_t[]){ c->context, per_token });
    if (e != TN_OK) {
        tn_state_free(&r);
        return e;
    }
    fill_turns(&r.turns);
    *s = r;
    return TN_OK;
}

void tn_state_free(tn_state *s)
{
    tn_free(&s->keys);
    tn_free(&s->values);
    tn_free(&s->turns);
    tn_free(&s->tokens);
    tn_free(&s->scratch);
}

// ANCHOR: head
/* One head for one token: compare its query with the n keys that it may
   see, and add up the values with these weights. */
static void attend(const float *query, const float *keys,
                   const float *values, size_t step, size_t n,
                   size_t size, float *score, float *out)
{
    float scale = 1.0f / sqrtf((float)size);
    for (size_t j = 0; j < n; j++)
        score[j] = tn_dot(query, keys + j * step, size) * scale;
    tn_softmax(score, n);
    for (size_t j = 0; j < n; j++)
        tn_axpy(score[j], values + j * step, out, size);
}
// ANCHOR_END: head

// ANCHOR: project
/* Queries, keys and values of the new tokens, turned by their position.
   k and v are rows of the cache. */
static tn_status project(tn_state *s, const tn_layer *w,
                         const tn_tensor *x, size_t pos, tn_tensor *q,
                         tn_tensor *k, tn_tensor *v)
{
    size_t size = s->turns.shape[1];
    tn_status e = s->product(q, x, &w->q, s->threads);
    if (e == TN_OK)
        e = s->product(k, x, &w->k, s->threads);
    if (e == TN_OK)
        e = s->product(v, x, &w->v, s->threads);
    if (e != TN_OK)
        return e;
    for (size_t t = 0; t < x->shape[0]; t++) {
        const float *turns = tn_at(&s->turns, pos + t, 0);
        for (size_t i = 0; i < q->shape[1]; i += size)
            tn_rotate(tn_at(q, t, i), turns, size);
        for (size_t i = 0; i < k->shape[1]; i += size)
            tn_rotate(tn_at(k, t, i), turns, size);
    }
    return TN_OK;
}
// ANCHOR_END: project

// ANCHOR: attention
tn_status tn_attention(tn_state *s, size_t layer, const tn_layer *w,
                       const tn_tensor *x, size_t pos, tn_tensor *out)
{
    const tn_config *c = &s->config;
    size_t rows = x->shape[0], size = c->dim / c->heads;
    size_t step = c->kv_heads * size, share = c->heads / c->kv_heads;
    float *buffer = tn_f32(&s->scratch);
    tn_tensor q = zeros(buffer, rows, c->dim);
    tn_tensor sum = zeros(buffer + rows * c->dim, rows, c->dim);
    float *score = buffer + 2 * rows * c->dim;
    tn_tensor k = cached(&s->keys, layer, pos, rows);
    tn_tensor v = cached(&s->values, layer, pos, rows);
    tn_status e = project(s, w, x, pos, &q, &k, &v);
    if (e != TN_OK)
        return e;
    /* the cache from position 0 on */
    const float *keys = tn_f32(&k) - pos * step;
    const float *values = tn_f32(&v) - pos * step;
    for (size_t t = 0; t < rows; t++)
        for (size_t h = 0; h < c->heads; h++)
            attend(tn_at(&q, t, h * size), keys + h / share * size,
                   values + h / share * size, step, pos + t + 1, size,
                   score, tn_at(&sum, t, h * size));
    return s->product(out, &sum, &w->o, s->threads);
}
// ANCHOR_END: attention

// ANCHOR: feed
tn_status tn_feed_forward(tn_state *s, const tn_layer *w,
                          const tn_tensor *x, tn_tensor *out)
{
    size_t rows = x->shape[0], hidden = s->config.hidden;
    float *buffer = tn_f32(&s->scratch);
    tn_tensor h = zeros(buffer, rows, hidden);
    tn_tensor g = zeros(buffer + rows * hidden, rows, hidden);
    tn_status e = s->product(&h, x, &w->up, s->threads);
    if (e == TN_OK)
        e = s->product(&g, x, &w->gate, s->threads);
    if (e != TN_OK)
        return e;
    tn_silu_times(tn_f32(&h), tn_f32(&g), rows * hidden);
    return s->product(out, &h, &w->down, s->threads);
}
// ANCHOR_END: feed

tn_status tn_run_layer(tn_state *s, size_t layer, const tn_layer *w,
                       tn_tensor *x, size_t pos)
{
    const tn_config *c = &s->config;
    if (x == NULL || w == NULL || x->ndim != 2 || x->dtype != TN_F32
        || layer >= c->layers)
        return TN_ERR_ARG;
    size_t rows = x->shape[0];
    if (x->shape[1] != c->dim || pos > c->context
        || rows > c->context - pos)
        return TN_ERR_SHAPE;
    if (x->stride[1] != 1)
        return TN_ERR_STRIDE;
    tn_tensor n = zeros(tn_f32(&s->scratch)
                            + c->context * (2 * c->dim + 2 * c->hidden
                                            + 1),
                        rows, c->dim);
    // ANCHOR: layer
    for (size_t t = 0; t < rows; t++)
        tn_rms_norm(tn_at(x, t, 0), tn_at(&n, t, 0), c->dim,
                    w->att_norm, 1e-5f);
    tn_status e = tn_attention(s, layer, w, &n, pos, x);
    if (e != TN_OK)
        return e;
    for (size_t t = 0; t < rows; t++)
        tn_rms_norm(tn_at(x, t, 0), tn_at(&n, t, 0), c->dim,
                    w->ffn_norm, 1e-5f);
    return tn_feed_forward(s, w, &n, x);
    // ANCHOR_END: layer
}
