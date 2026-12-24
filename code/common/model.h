/* A whole language model: a file with weights, and text in tokens. */
#ifndef TN_MODEL_H
#define TN_MODEL_H

#include "transformer.h"

// ANCHOR: model
typedef struct {
    tn_config config;
    tn_weights embedding; /* vocab x dim: a row for each token */
    tn_layer *layers;
    const float *last_norm; /* dim gains */
    tn_weights output;      /* vocab x dim, often the embedding again */
    int shared;             /* 1 if it is the embedding */
    tn_tensor numbers;      /* the memory behind the floats */
} tn_model;
// ANCHOR_END: model

/* The file starts with these seven numbers: dim, hidden, layers, heads,
   kv_heads, vocab and context. */
enum { TN_HEADER = 7 };

/* Read a file in the format of llama2.c. */
tn_status tn_model_load(tn_model *m, const char *path);

/* The same for numbers that are in memory already. They follow the
   header in the file. The model points into them and does not own
   them. count says how many there are. */
tn_status tn_model_set(tn_model *m, const int32_t header[TN_HEADER],
                       float *numbers, size_t count);

/* Turn all matrices into int8 and release the floats. After an error
   the model is empty. */
tn_status tn_model_quantize(tn_model *m);

void tn_model_free(tn_model *m);

/* Run n tokens that start at position pos. logits gets vocab numbers
   for the token that follows them. */
tn_status tn_model_run(const tn_model *m, tn_state *s, const int *token,
                       size_t n, size_t pos, float *logits);

/* The index of the largest number, or the first one of several */
size_t tn_largest(const float *x, size_t n);

#endif
