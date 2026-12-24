/* Two matrices of the feed-forward step have the same shape. Exchange
   them, as a loader does that reads the file in the wrong order. */
#include "../story.h"

int main(void)
{
    tn_model m;
    tn_tokenizer words;
    MUST(tn_model_load(&m, "models/stories15M.bin"));
    MUST(tn_tokenizer_load(&words, "models/tokenizer.bin",
                           m.config.vocab));
    for (size_t l = 0; l < m.config.layers; l++) {
        tn_weights up = m.layers[l].up;
        m.layers[l].up = m.layers[l].gate;
        m.layers[l].gate = up;
    }
    tell(&m, &words, "Once upon a time", 60);
    tn_tokenizer_free(&words);
    tn_model_free(&m);
    return 0;
}
