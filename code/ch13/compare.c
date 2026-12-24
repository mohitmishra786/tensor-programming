/* Does the library choose the same tokens as the program that came with
   the model? Usage: compare TOKENS [int8]
   With int8, print how far the int8 weights agree. That depends on the
   processor a little, because each adds up floats in its own order. */
#define TESTING /* run.c then leaves out its main */
#include <run.c>

#include "bench.h"
#include "check.h"
#include "model.h"
#include "tokenizer.h"

static const char *const prompts[] = {
    "Once upon a time", "Lily and Ben went to the park",
    "The old dog was very", "One day, a boy named Tom found a key",
    "It was raining, so"
};
/* Spaces, letters outside ASCII, and characters without a token */
static const char *const strange[] = {
    "", " ", "  two  spaces ", "naïve café", "line\nbreak\ttab",
    "日本語", "a smile: 😀", "\x01\x7f", "aaaaaaaaaaaaaaaaa",
    "UPPER lower 12345", "\xc3", "\x80\x80\x80\x80\x80\x80"
};
enum { MAX = 256 };

typedef struct {
    int token[MAX];
    size_t prompt, n; /* tokens in the prompt, and in total */
} story;

// ANCHOR: reference
static story by_reference(Transformer *t, Tokenizer *z,
                          const char *prompt, size_t more)
{
    story s = { .n = 0 };
    int n;
    encode(z, (char *)(uintptr_t)prompt, 1, 0, s.token, &n);
    s.prompt = s.n = (size_t)n;
    for (size_t pos = 0; s.n < s.prompt + more; pos++) {
        float *logits = forward(t, s.token[pos], (int)pos);
        if (pos + 1 < s.n) /* still inside the prompt */
            continue;
        s.token[s.n] = sample_argmax(logits, t->config.vocab_size);
        if (s.token[s.n++] == TN_BEGIN)
            break;
    }
    return s;
}
// ANCHOR_END: reference

static story by_library(const tn_model *m, const tn_tokenizer *z,
                        const char *prompt, size_t more, float *logits)
{
    story r = { .n = 0 };
    tn_state s;
    MUST(tn_state_create(&s, &m->config));
    MUST(tn_encode(z, prompt, r.token, MAX, &r.prompt));
    r.n = r.prompt;
    for (size_t pos = 0; r.n < r.prompt + more;) {
        MUST(tn_model_run(m, &s, r.token + pos, r.n - pos, pos,
                          logits));
        pos = r.n;
        r.token[r.n] = (int)tn_largest(logits, m->config.vocab);
        if (r.token[r.n++] == TN_BEGIN)
            break;
    }
    tn_state_free(&s);
    return r;
}

/* New tokens before the first one that is different */
static size_t same_start(const story *a, const story *b)
{
    size_t i = 0;
    while (i < a->n && i < b->n && a->token[i] == b->token[i])
        i++;
    return i < a->prompt ? 0 : i - a->prompt;
}

/* Give a model the story of the reference, and count how often it would
   choose the token that comes next. */
static size_t same_choices(const tn_model *m, const story *want,
                           float *logits)
{
    tn_state s;
    size_t same = 0, pos = 0;
    MUST(tn_state_create(&s, &m->config));
    for (size_t n = want->prompt; n < want->n; n++) {
        MUST(tn_model_run(m, &s, want->token + pos, n - pos, pos,
                          logits));
        pos = n;
        same += (int)tn_largest(logits, m->config.vocab)
                == want->token[n];
    }
    tn_state_free(&s);
    return same;
}

/* How far ahead is the best logit of the f32 model? Returns the median
   over the story. *here is the distance to the token that the other
   story has at its first difference. */
static double lead(const tn_model *m, const story *want,
                   const story *other, float *logits, double *here)
{
    double all[MAX] = { 0.0 };
    size_t first = want->prompt + same_start(want, other), pos = 0;
    tn_state s;
    MUST(tn_state_create(&s, &m->config));
    *here = 0.0;
    for (size_t n = want->prompt; n < want->n; n++) {
        MUST(tn_model_run(m, &s, want->token + pos, n - pos, pos,
                          logits));
        pos = n;
        float best = logits[want->token[n]];
        if (n == first && n < other->n)
            *here = (double)(best - logits[other->token[n]]);
        logits[want->token[n]] = -INFINITY;
        all[n - want->prompt] = (double)(
            best - logits[tn_largest(logits, m->config.vocab)]);
    }
    tn_state_free(&s);
    return tn_summary(all, want->n - want->prompt).median;
}

static int compare_text(Tokenizer *z, const tn_tokenizer *words)
{
    int bad = 0;
    for (size_t i = 0; i < sizeof strange / sizeof *strange; i++) {
        int a[MAX], b[MAX], na;
        size_t nb;
        encode(z, (char *)(uintptr_t)strange[i], 1, 0, a, &na);
        MUST(tn_encode(words, strange[i], b, MAX, &nb));
        if ((size_t)na != nb || memcmp(a, b, nb * sizeof *b) != 0) {
            printf("FAIL text %zu has other tokens\n", i);
            bad++;
        }
    }
    return bad;
}

int main(int argc, char **argv)
{
    char weights[] = "models/stories15M.bin";
    char vocabulary[] = "models/tokenizer.bin";
    size_t more = argc > 1 ? strtoul(argv[1], NULL, 10) : 100;
    if (more < 1 || more > 200) {
        fprintf(stderr, "usage: %s [1 to 200] [int8]\n", argv[0]);
        return 2;
    }
    Transformer t;
    Tokenizer z;
    tn_model m, small;
    tn_tokenizer words;
    build_transformer(&t, weights);
    build_tokenizer(&z, vocabulary, t.config.vocab_size);
    MUST(tn_model_load(&m, weights));
    MUST(tn_model_load(&small, weights));
    MUST(tn_model_quantize(&small));
    MUST(tn_tokenizer_load(&words, vocabulary, m.config.vocab));
    float *logits = malloc(m.config.vocab * sizeof *logits);
    if (logits == NULL)
        return 1;
    int failures = compare_text(&z, &words);
    int all = argc > 2 && strcmp(argv[2], "int8") == 0;
    if (all)
        puts("prompt,new,same_start,same_choice,lead,median_lead");
    else
        puts("prompt                               new tokens   same");
    for (size_t i = 0; i < sizeof prompts / sizeof *prompts; i++) {
        story want = by_reference(&t, &z, prompts[i], more);
        size_t count = want.n - want.prompt;
        if (all) {
            double here;
            story int8 = by_library(&small, &words, prompts[i], more,
                                    logits);
            double median = lead(&m, &want, &int8, logits, &here);
            printf("\"%s\",%zu,%zu,%zu,%.3f,%.3f\n", prompts[i], count,
                   same_start(&want, &int8),
                   same_choices(&small, &want, logits), here, median);
            continue;
        }
        story f32 = by_library(&m, &words, prompts[i], more, logits);
        printf("%-36s %10zu %6zu\n", prompts[i], count,
               same_start(&want, &f32));
        failures += same_start(&want, &f32) != count;
    }
    free(logits);
    tn_tokenizer_free(&words);
    tn_model_free(&small);
    tn_model_free(&m);
    free_tokenizer(&z);
    free_transformer(&t);
    if (failures)
        printf("%d failures\n", failures);
    return failures != 0;
}
