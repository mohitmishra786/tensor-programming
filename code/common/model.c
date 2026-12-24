#include "model.h"

#include "nn.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* How many floats must follow the header. The sizes are at most 2^20,
   so 64 bits are enough here. A size_t may have only 32. */
static tn_status count_numbers(const tn_model *m, size_t *count)
{
    const tn_config *c = &m->config;
    uint64_t d = c->dim, size = d / c->heads, kv = c->kv_heads * size;
    uint64_t layer = 2 * d + 2 * d * d + 2 * kv * d + 3 * c->hidden * d;
    uint64_t matrix = c->vocab * d;
    uint64_t n = matrix + c->layers * layer + d + c->context * size
                 + (m->shared ? 0 : matrix);
    if (n > SIZE_MAX / sizeof(float))
        return TN_ERR_FILE;
    *count = (size_t)n;
    return TN_OK;
}

// ANCHOR: config
/* Fill in the sizes, or fail if one of them makes no sense. Each is at
   most 2^20, so that the count of all numbers fits into 64 bits. */
static tn_status read_header(tn_model *m, const int32_t *header,
                             size_t *count)
{
    size_t *size[TN_HEADER] = {
        &m->config.dim,   &m->config.hidden,   &m->config.layers,
        &m->config.heads, &m->config.kv_heads, &m->config.vocab,
        &m->config.context
    };
    for (int i = 0; i < TN_HEADER; i++) {
        int64_t n = header[i];
        if (i == 5) { /* a negative number: output has its own matrix */
            m->shared = n > 0;
            n = n < 0 ? -n : n;
        }
        if (n < 1 || n > 1 << 20)
            return TN_ERR_FILE;
        *size[i] = (size_t)n;
    }
    if (m->config.dim % m->config.heads != 0
        || m->config.heads % m->config.kv_heads != 0
        || m->config.dim / m->config.heads % 2 != 0)
        return TN_ERR_FILE;
    return count_numbers(m, count);
}
// ANCHOR_END: config

/* The next rows x cols numbers of the file */
static tn_weights take(float **next, size_t rows, size_t cols)
{
    tn_tensor t = { .ndim = 2, .shape = { rows, cols },
                    .stride = { (ptrdiff_t)cols, 1 },
                    .data = *next, .dtype = TN_F32 };
    *next += rows * cols;
    return (tn_weights){ .f32 = t };
}

// ANCHOR: find
/* The file has the first matrix of all layers, then the second matrix
   of all layers, and so on. */
static void find_weights(tn_model *m, float *next)
{
    const tn_config *c = &m->config;
    size_t d = c->dim, size = d / c->heads, kv = c->kv_heads * size;
    size_t n = c->layers, i;
    tn_layer *w = m->layers;
    m->embedding = take(&next, c->vocab, d);
    for (i = 0; i < n; i++) w[i].att_norm = take(&next, 1, d).f32.data;
    for (i = 0; i < n; i++) w[i].q = take(&next, d, d);
    for (i = 0; i < n; i++) w[i].k = take(&next, kv, d);
    for (i = 0; i < n; i++) w[i].v = take(&next, kv, d);
    for (i = 0; i < n; i++) w[i].o = take(&next, d, d);
    for (i = 0; i < n; i++) w[i].ffn_norm = take(&next, 1, d).f32.data;
    for (i = 0; i < n; i++) w[i].up = take(&next, c->hidden, d);
    for (i = 0; i < n; i++) w[i].down = take(&next, d, c->hidden);
    for (i = 0; i < n; i++) w[i].gate = take(&next, c->hidden, d);
    m->last_norm = take(&next, 1, d).f32.data;
    take(&next, c->context, size); /* old sines and cosines, unused */
    m->output = m->shared ? m->embedding : take(&next, c->vocab, d);
}
// ANCHOR_END: find

tn_status tn_model_set(tn_model *m, const int32_t header[TN_HEADER],
                       float *numbers, size_t count)
{
    size_t want = 0;
    tn_model r = { .shared = 0 };
    if (m == NULL || header == NULL || numbers == NULL)
        return TN_ERR_ARG;
    tn_status e = read_header(&r, header, &want);
    if (e != TN_OK)
        return e;
    if (count != want)
        return TN_ERR_FILE;
    r.layers = calloc(r.config.layers, sizeof *r.layers);
    if (r.layers == NULL)
        return TN_ERR_MEMORY;
    find_weights(&r, numbers);
    *m = r;
    return TN_OK;
}

// ANCHOR: load
tn_status tn_model_load(tn_model *m, const char *path)
{
    int32_t header[TN_HEADER];
    size_t count = 0;
    tn_model sizes = { .shared = 0 };
    tn_tensor numbers = { 0 };
    FILE *f = path == NULL || m == NULL ? NULL : fopen(path, "rb");
    if (f == NULL)
        return TN_ERR_FILE;
    tn_status e = TN_ERR_FILE;
    if (fread(header, sizeof header, 1, f) == 1)
        e = read_header(&sizes, header, &count);
    if (e == TN_OK)
        e = tn_create(&numbers, TN_F32, 1, &count);
    if (e == TN_OK
        && (fread(numbers.data, sizeof(float), count, f) != count
            || fgetc(f) != EOF))
        e = TN_ERR_FILE;
    if (e == TN_OK)
        e = tn_model_set(m, header, numbers.data, count);
    fclose(f);
    if (e == TN_OK)
        m->numbers = numbers;
    else
        tn_free(&numbers);
    return e;
}
// ANCHOR_END: load

/* Replace the floats of one matrix by int8. */
static tn_status shrink(tn_weights *w)
{
    tn_status e = tn_q8_create(&w->q8, &w->f32);
    memset(&w->f32, 0, sizeof w->f32); /* it was a view */
    return e;
}

tn_status tn_model_quantize(tn_model *m)
{
    if (m == NULL || m->layers == NULL || m->embedding.f32.data == NULL)
        return TN_ERR_ARG;
    size_t d = m->config.dim, n = m->config.layers;
    tn_tensor norms;
    tn_status e = tn_create(&norms, TN_F32, 2,
                            (size_t[]){ 2 * n + 1, d });
    if (e != TN_OK) {
        tn_model_free(m);
        return e;
    }
    float *to = memcpy(tn_at(&norms, 2 * n, 0), m->last_norm,
                       d * sizeof(float));
    m->last_norm = to;
    e = shrink(&m->embedding);
    if (m->shared)
        m->output = m->embedding;
    else if (e == TN_OK)
        e = shrink(&m->output);
    for (size_t l = 0; l < n; l++) {
        tn_layer *w = &m->layers[l];
        tn_weights *all[] = { &w->q, &w->k, &w->v, &w->o,
                              &w->up, &w->gate, &w->down };
        w->att_norm = memcpy(tn_at(&norms, 2 * l, 0), w->att_norm,
                             d * sizeof(float));
        w->ffn_norm = memcpy(tn_at(&norms, 2 * l + 1, 0), w->ffn_norm,
                             d * sizeof(float));
        for (size_t i = 0; i < 7 && e == TN_OK; i++)
            e = shrink(all[i]);
    }
    tn_free(&m->numbers);
    m->numbers = norms;
    if (e != TN_OK)
        tn_model_free(m);
    return e;
}

void tn_model_free(tn_model *m)
{
    if (m == NULL)
        return;
    for (size_t l = 0; m->layers != NULL && l < m->config.layers; l++) {
        tn_layer *w = &m->layers[l];
        tn_weights *all[] = { &w->q, &w->k, &w->v, &w->o,
                              &w->up, &w->gate, &w->down };
        for (size_t i = 0; i < 7; i++)
            tn_q8_free(&all[i]->q8);
    }
    if (!m->shared)
        tn_q8_free(&m->output.q8);
    tn_q8_free(&m->embedding.q8);
    tn_free(&m->numbers);
    free(m->layers);
    memset(m, 0, sizeof *m);
}

// ANCHOR: embed
/* The row of one token as floats */
static void embed(const tn_weights *w, size_t token, float *x, size_t n)
{
    if (w->f32.data != NULL) {
        memcpy(x, tn_at(&w->f32, token, 0), n * sizeof *x);
        return;
    }
    const int8_t *q = (const int8_t *)w->q8.data.data + token * n;
    float scale = tn_f32(&w->q8.scale)[token];
    for (size_t i = 0; i < n; i++)
        x[i] = (float)q[i] * scale;
}
// ANCHOR_END: embed

size_t tn_largest(const float *x, size_t n)
{
    size_t best = 0;
    for (size_t i = 1; i < n; i++)
        if (x[i] > x[best])
            best = i;
    return best;
}

tn_status tn_model_run(const tn_model *m, tn_state *s, const int *token,
                       size_t n, size_t pos, float *logits)
{
    if (m == NULL || s == NULL || token == NULL || logits == NULL
        || n == 0 || m->layers == NULL)
        return TN_ERR_ARG;
    if (m->config.dim != s->config.dim || pos > s->config.context
        || n > s->config.context - pos)
        return TN_ERR_SHAPE;
    for (size_t i = 0; i < n; i++)
        if (token[i] < 0 || (size_t)token[i] >= m->config.vocab)
            return TN_ERR_ARG;
    // ANCHOR: run
    size_t d = m->config.dim, vocab = m->config.vocab;
    tn_tensor x = s->tokens;
    x.owner = 0;
    x.shape[0] = n;
    for (size_t i = 0; i < n; i++)
        embed(&m->embedding, (size_t)token[i], tn_at(&x, i, 0), d);
    for (size_t l = 0; l < m->config.layers; l++) {
        tn_status e = tn_run_layer(s, l, &m->layers[l], &x, pos);
        if (e != TN_OK)
            return e;
    }
    /* only the last row says what comes next */
    float *last = tn_at(&x, n - 1, 0);
    tn_rms_norm(last, last, d, m->last_norm, 1e-5f);
    tn_tensor row = { .ndim = 2, .shape = { 1, d },
                      .stride = { (ptrdiff_t)d, 1 }, .data = last };
    tn_tensor out = { .ndim = 2, .shape = { 1, vocab },
                      .stride = { (ptrdiff_t)vocab, 1 },
                      .data = logits };
    memset(logits, 0, vocab * sizeof *logits);
    return s->product(&out, &row, &m->output, s->threads);
    // ANCHOR_END: run
}
