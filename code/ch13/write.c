/* Write a story: write PROMPT [TOKENS] [int8] */
#include "bench.h"
#include "story.h"

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s PROMPT [TOKENS] [int8]\n", argv[0]);
        return 2;
    }
    size_t more = argc > 2 ? strtoul(argv[2], NULL, 10) : 200;
    tn_model m;
    tn_tokenizer words;
    MUST(tn_model_load(&m, "models/stories15M.bin"));
    if (argc > 3 && strcmp(argv[3], "int8") == 0)
        MUST(tn_model_quantize(&m));
    MUST(tn_tokenizer_load(&words, "models/tokenizer.bin",
                           m.config.vocab));
    double start = tn_now();
    size_t n = tell(&m, &words, argv[1], more);
    fprintf(stderr, "%zu tokens, %.0f in a second\n", n,
            (double)n * 1e9 / (tn_now() - start));
    tn_tokenizer_free(&words);
    tn_model_free(&m);
    return 0;
}
