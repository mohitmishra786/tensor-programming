/* The time for a token with each part of the library that the book has
   built. Usage: speed [STAGE], to run only one of them for a profile */
#include "bench.h"
#include "check.h"
#include "isa.h"
#include "matmul.h"
#include "model.h"
#include "tokenizer.h"

enum { WARM = 8, TOKENS = 72, LONG = 240 };

/* Chapter 2: a dot product for each element */
static tn_status plain(tn_tensor *y, const tn_tensor *x,
                       const tn_weights *w, int threads)
{
    tn_tensor b;
    (void)threads;
    MUST(tn_transpose(&b, &w->f32, 0, 1));
    return tn_matmul_ref(y, x, &b);
}

/* From here on, w is stored with a column for each output. */
static tn_status loop_order(tn_tensor *y, const tn_tensor *x,
                            const tn_weights *w, int threads)
{
    (void)threads;
    return tn_matmul_ikj(y, x, &w->f32);
}

// ANCHOR: packed
static tn_workspace work = { .threads = 1 };

static tn_status packed(tn_tensor *y, const tn_tensor *x,
                        const tn_weights *w, int threads)
{
    (void)threads;
    return tn_matmul(y, x, &w->f32, &work);
}
// ANCHOR_END: packed

static const struct {
    const char *name;
    tn_product_fn *product;
    int vectors, flipped, int8, threads;
} stage[] = {
    { "plain loops", plain, 0, 0, 0, 1 },
    { "loop order", loop_order, 0, 1, 0, 1 },
    { "packed, plain kernel", packed, 0, 1, 0, 1 },
    { "packed, vector kernel", packed, 1, 1, 0, 1 },
    { "not packed", tn_product, 1, 0, 0, 1 },
    { "threads", tn_product, 1, 0, 0, 0 },
    { "int8", tn_product, 1, 0, 1, 1 },
    { "int8, threads", tn_product, 1, 0, 1, 0 },
};
enum { STAGES = sizeof stage / sizeof *stage };

/* A copy with rows and columns exchanged */
static tn_weights flip(const tn_weights *w)
{
    size_t rows = w->f32.shape[0], cols = w->f32.shape[1];
    tn_weights r = { .q8 = w->q8 };
    MUST(tn_create(&r.f32, TN_F32, 2, (size_t[]){ cols, rows }));
    for (size_t i = 0; i < rows; i++)
        for (size_t j = 0; j < cols; j++)
            *tn_at(&r.f32, j, i) = *tn_at(&w->f32, i, j);
    return r;
}

/* The copies stay until the program ends. */
static void flip_all(tn_model *m)
{
    m->output = flip(&m->embedding);
    for (size_t l = 0; l < m->config.layers; l++) {
        tn_layer *w = &m->layers[l];
        tn_weights *all[] = { &w->q, &w->k, &w->v, &w->o,
                              &w->up, &w->gate, &w->down };
        for (size_t i = 0; i < 7; i++)
            *all[i] = flip(all[i]);
    }
}

/* Write tokens with one stage and time each of them. */
static void run(size_t k, const tn_model *m, const tn_tokenizer *words,
                size_t tokens, int *text, double *sample)
{
    static float logits[1 << 16];
    tn_state s;
    size_t n, pos = 0;
    MUST(tn_use_isa(stage[k].vectors ? tn_best_isa() : TN_ISA_C));
    MUST(tn_state_create(&s, &m->config));
    s.product = stage[k].product;
    s.threads = stage[k].threads;
    MUST(tn_encode(words, "Once upon a time", text, 32, &n));
    MUST(tn_model_run(m, &s, text, n, pos, logits));
    for (size_t i = 0; i < tokens; i++) {
        pos += n;
        n = 1;
        text[pos] = (int)tn_largest(logits, m->config.vocab);
        double start = tn_now();
        MUST(tn_model_run(m, &s, text + pos, n, pos, logits));
        sample[i] = tn_now() - start;
    }
    tn_state_free(&s);
}

int main(int argc, char **argv)
{
    static int text[STAGES][LONG + 40];
    static double sample[LONG];
    tn_tokenizer words;
    size_t only = argc > 1 ? strtoul(argv[1], NULL, 10) : STAGES;
    puts("stage,ms,q1,q3,min,tokens_per_second");
    for (size_t k = 0; k < STAGES; k++) {
        if (only < STAGES && k != only)
            continue;
        tn_model m;
        MUST(tn_model_load(&m, "models/stories15M.bin"));
        if (m.config.vocab > 1 << 16)
            return 1;
        MUST(tn_tokenizer_load(&words, "models/tokenizer.bin",
                               m.config.vocab));
        if (stage[k].flipped)
            flip_all(&m);
        if (stage[k].int8)
            MUST(tn_model_quantize(&m));
        size_t tokens = only < STAGES ? LONG : TOKENS;
        /* long enough that a profile does not show the loading */
        for (int i = 0; i < (only < STAGES ? 10 : 1); i++)
            run(k, &m, &words, tokens, text[k], sample);
        if (only == STAGES && !stage[k].int8
            && memcmp(text[0], text[k], sizeof text[0]) != 0) {
            fprintf(stderr, "%s: other tokens\n", stage[k].name);
            return 1;
        }
        tn_stats t = tn_summary(sample + WARM, tokens - WARM);
        printf("\"%s\",%.4f,%.4f,%.4f,%.4f,%.1f\n", stage[k].name,
               t.median / 1e6, t.q1 / 1e6, t.q3 / 1e6, t.min / 1e6,
               1e9 / t.median);
        fflush(stdout);
        tn_tokenizer_free(&words);
        if (!stage[k].flipped)
            tn_model_free(&m);
    }
    return 0;
}
