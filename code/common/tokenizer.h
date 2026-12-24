/* Text to tokens and back, with the vocabulary of llama2.c. */
#ifndef TN_TOKENIZER_H
#define TN_TOKENIZER_H

#include "tensor.h"

enum {
    TN_BEGIN = 1,      /* the token that starts every text */
    TN_FIRST_BYTE = 3, /* tokens 3 to 258 stand for single bytes */
};

// ANCHOR: type
typedef struct {
    size_t count;       /* how many tokens there are */
    size_t longest;     /* bytes in the longest piece */
    const char **piece; /* the text of each token */
    float *score;       /* larger means: join this one earlier */
    int *sorted;        /* the tokens in the order of their text */
    char *file;         /* the memory behind the pieces */
} tn_tokenizer;
// ANCHOR_END: type

/* Read tokenizer.bin. count is the vocab of the model. */
tn_status tn_tokenizer_load(tn_tokenizer *t, const char *path,
                            size_t count);
void tn_tokenizer_free(tn_tokenizer *t);

/* Turn a text into tokens, with TN_BEGIN in front. token needs room for
   strlen(text) + 2 of them, and max says how many fit. */
tn_status tn_encode(const tn_tokenizer *t, const char *text, int *token,
                    size_t max, size_t *n);

/* The text of a token that follows the token before. byte is used when
   the token stands for a single byte. */
const char *tn_piece(const tn_tokenizer *t, int before, int token,
                     char byte[2]);

#endif
