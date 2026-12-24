/* The layers of a language model. Chapter 12 explains them. */
#ifndef TN_TRANSFORMER_H
#define TN_TRANSFORMER_H

#include "quant.h"

// ANCHOR: config
typedef struct {
    size_t dim;      /* floats for each token */
    size_t hidden;   /* floats inside the feed-forward step */
    size_t layers;
    size_t heads;    /* each works on dim / heads floats */
    size_t kv_heads; /* heads with keys and values of their own */
    size_t vocab;    /* different tokens */
    size_t context;  /* the longest text, in tokens */
} tn_config;
// ANCHOR_END: config

// ANCHOR: weights
/* A matrix of weights with one row per output, in f32 or in int8. The
   unused one has data == NULL. */
typedef struct {
    tn_tensor f32;
    tn_q8 q8;
} tn_weights;

/* y += x * transpose(w), with one of the products of the library */
typedef tn_status tn_product_fn(tn_tensor *y, const tn_tensor *x,
                                const tn_weights *w, int threads);
tn_product_fn tn_product;

typedef struct {
    const float *att_norm, *ffn_norm; /* dim gains each */
    tn_weights q, k, v, o;            /* attention */
    tn_weights up, gate, down;        /* feed-forward */
} tn_layer;
// ANCHOR_END: weights

// ANCHOR: state
/* Everything that changes while a model runs. */
typedef struct {
    tn_config config;
    tn_tensor keys, values; /* layers x context x kv_heads x size */
    tn_tensor turns;        /* context x size: cos and sin, in pairs */
    tn_tensor tokens;       /* context x dim: the rows of new tokens */
    tn_tensor scratch;
    tn_product_fn *product; /* tn_product, or another one */
    int threads;            /* 0 lets the library choose */
} tn_state;
// ANCHOR_END: state

tn_status tn_state_create(tn_state *s, const tn_config *config);
void tn_state_free(tn_state *s);

/* Run one layer for the tokens at positions pos, pos + 1 and so on. x
   has one row for each of them and is changed in place. The keys and
   values of all earlier positions are in the cache. */
tn_status tn_run_layer(tn_state *s, size_t layer, const tn_layer *w,
                       tn_tensor *x, size_t pos);

/* The two halves of it. They add their result to out. x is already
   normalised. */
tn_status tn_attention(tn_state *s, size_t layer, const tn_layer *w,
                       const tn_tensor *x, size_t pos, tn_tensor *out);
tn_status tn_feed_forward(tn_state *s, const tn_layer *w,
                          const tn_tensor *x, tn_tensor *out);

/* Turn the pairs of x by the angles for one position. turns has n
   floats: the cosine and the sine for each pair. */
void tn_rotate(float *x, const float *turns, size_t n);

#endif
