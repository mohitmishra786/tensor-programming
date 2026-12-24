/* Print the tokens of a few texts. */
#include "check.h"
#include "tokenizer.h"

int main(void)
{
    static const char *const text[] = {
        "Once upon a time", "The unhappy tortoise",
        "caf\xc3\xa9 \xf0\x9f\x98\x80" /* ends with an emoji */
    };
    tn_tokenizer t;
    MUST(tn_tokenizer_load(&t, "models/tokenizer.bin", 32000));
    for (size_t i = 0; i < sizeof text / sizeof *text; i++) {
        int token[64];
        size_t n;
        if (i > 0)
            puts("");
        MUST(tn_encode(&t, text[i], token, 64, &n));
        for (size_t k = 1; k < n; k++)
            printf("[%s]", t.piece[token[k]]);
        puts("");
        for (size_t k = 1; k < n; k++)
            printf("%d ", token[k]);
        puts("");
    }
    tn_tokenizer_free(&t);
    return 0;
}
