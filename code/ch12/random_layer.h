/* A layer with random weights, for tests and measurements. */
#ifndef CH12_RANDOM_LAYER_H
#define CH12_RANDOM_LAYER_H

#include "check.h"
#include "transformer.h"

/* The model of chapter 13: 15 million weights */
static const tn_config stories = { .dim = 288, .hidden = 768,
                                   .layers = 6, .heads = 6,
                                   .kv_heads = 6, .vocab = 32000,
                                   .context = 256 };

static inline tn_tensor random_matrix(size_t rows, size_t cols,
                                      float size, uint64_t seed)
{
    tn_tensor t;
    MUST(tn_create(&t, TN_F32, 2, (size_t[]){ rows, cols }));
    MUST(tn_random(&t, seed));
    for (size_t i = 0; i < rows * cols; i++)
        tn_f32(&t)[i] *= size;
    return t;
}

/* The gains are 1, and rows of weights have a length of about 1. */
static inline tn_layer random_layer(const tn_config *c, uint64_t seed)
{
    size_t size = c->dim / c->heads, d = c->dim;
    float small = sqrtf(3.0f / (float)d);
    float *ones = malloc(d * sizeof *ones);
    if (ones == NULL)
        exit(1);
    for (size_t i = 0; i < d; i++)
        ones[i] = 1.0f;
    tn_layer w = { .att_norm = ones, .ffn_norm = ones };
    seed *= 8;
    w.q.f32 = random_matrix(d, d, small, seed);
    w.k.f32 = random_matrix(c->kv_heads * size, d, small, seed + 1);
    w.v.f32 = random_matrix(c->kv_heads * size, d, small, seed + 2);
    w.o.f32 = random_matrix(d, d, small, seed + 3);
    w.up.f32 = random_matrix(c->hidden, d, small, seed + 4);
    w.gate.f32 = random_matrix(c->hidden, d, small, seed + 5);
    w.down.f32 = random_matrix(d, c->hidden, small, seed + 6);
    return w;
}

static inline void free_layer(tn_layer *w)
{
    free((void *)(uintptr_t)w->att_norm);
    tn_free(&w->q.f32);
    tn_free(&w->k.f32);
    tn_free(&w->v.f32);
    tn_free(&w->o.f32);
    tn_free(&w->up.f32);
    tn_free(&w->gate.f32);
    tn_free(&w->down.f32);
}

#endif
