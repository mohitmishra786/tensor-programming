/* Print a prompt and let the model continue it. */
#ifndef CH13_STORY_H
#define CH13_STORY_H

#include "check.h"
#include "model.h"
#include "tokenizer.h"

/* Returns the number of new tokens. At each step this takes the most
   likely one. */
static inline size_t tell(const tn_model *m, const tn_tokenizer *words,
                          const char *prompt, size_t more)
{
    tn_state s;
    size_t room = strlen(prompt) + 2, n, written = 0;
    int *token = malloc(room * sizeof *token);
    float *logits = malloc(m->config.vocab * sizeof *logits);
    char byte[2];
    if (token == NULL || logits == NULL)
        exit(1);
    MUST(tn_state_create(&s, &m->config));
    MUST(tn_encode(words, prompt, token, room, &n));
    for (size_t i = 1; i < n; i++)
        fputs(tn_piece(words, token[i - 1], token[i], byte), stdout);
    if (n > s.config.context)
        more = 0; /* no room for a single new token */
    // ANCHOR: loop
    for (size_t pos = 0; written < more && pos + n <= s.config.context;
         written++) {
        MUST(tn_model_run(m, &s, token, n, pos, logits));
        int last = token[n - 1];
        int next = (int)tn_largest(logits, m->config.vocab);
        if (next == TN_BEGIN) /* the story is over */
            break;
        fputs(tn_piece(words, last, next, byte), stdout);
        fflush(stdout);
        pos += n;
        token[0] = next;
        n = 1;
    }
    // ANCHOR_END: loop
    puts("");
    free(token);
    free(logits);
    tn_state_free(&s);
    return written;
}

#endif
