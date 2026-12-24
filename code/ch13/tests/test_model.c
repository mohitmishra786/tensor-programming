/* The model on a small file with random numbers. compare.c checks that
   the real model writes the right text. */
#include "check.h"
#include "model.h"

#include <unistd.h>

enum { DIM = 16, HIDDEN = 24, LAYERS = 2, HEADS = 4, KV = 2,
       VOCAB = 40, CONTEXT = 12, SIZE = DIM / HEADS };
enum { MATRIX = VOCAB * DIM,
       LAYER = 2 * DIM + 2 * DIM * DIM + 2 * KV * SIZE * DIM
               + 3 * HIDDEN * DIM,
       SHARED = MATRIX + LAYERS * LAYER + DIM + CONTEXT * SIZE,
       ALL = SHARED + MATRIX };

/* Write the header and count numbers into a new file. */
static void write_file(char *path, const int32_t *header,
                       const tn_tensor *numbers, size_t count)
{
    strcpy(path, "/tmp/tn_model_XXXXXX");
    int fd = mkstemp(path);
    FILE *f = fd < 0 ? NULL : fdopen(fd, "wb");
    if (f == NULL || fwrite(header, 4, TN_HEADER, f) != TN_HEADER
        || fwrite(numbers->data, 4, count, f) != count
        || fclose(f) != 0) {
        perror(path);
        exit(1);
    }
}

static tn_status load(const int32_t *header, const tn_tensor *numbers,
                      size_t count, tn_model *m)
{
    char path[32];
    write_file(path, header, numbers, count);
    tn_status e = tn_model_load(m, path);
    unlink(path);
    return e;
}

/* The logits after the last of eight tokens, that arrive in groups */
static void run(const tn_model *m, size_t group, float *logits)
{
    static const int token[8] = { 1, 7, 39, 0, 12, 7, 7, 30 };
    tn_state s;
    MUST(tn_state_create(&s, &m->config));
    for (size_t pos = 0; pos < 8; pos += group)
        MUST(tn_model_run(m, &s, token + pos, group, pos, logits));
    tn_state_free(&s);
}

static double distance(const float *a, const float *b)
{
    double most = 0.0, size = 0.0;
    for (int i = 0; i < VOCAB; i++) {
        most = fmax(most, fabs((double)a[i] - (double)b[i]));
        size = fmax(size, fabs((double)a[i]));
    }
    return most / size;
}

static int check(const char *what, int right)
{
    if (!right)
        printf("FAIL %s\n", what);
    return !right;
}

static int test_places(const int32_t *header, const tn_tensor *numbers,
                       size_t count)
{
    const float *x = tn_f32(numbers), *p = x + MATRIX + LAYERS * DIM;
    tn_model m;
    MUST(load(header, numbers, count, &m));
    const tn_layer *w = &m.layers[1];
    int bad = check("second q", *tn_at(&w->q.f32, 0, 0)
                                    == p[DIM * DIM]);
    p += LAYERS * (2 * DIM * DIM + 2 * KV * SIZE * DIM + DIM);
    bad += check("second up", *tn_at(&w->up.f32, 0, 0)
                                  == p[HIDDEN * DIM]);
    p += LAYERS * HIDDEN * DIM;
    bad += check("second down", *tn_at(&w->down.f32, 1, 0)
                                    == p[HIDDEN * DIM + HIDDEN]);
    p += LAYERS * HIDDEN * DIM;
    bad += check("second gate", *tn_at(&w->gate.f32, 0, 0)
                                    == p[HIDDEN * DIM]);
    p += LAYERS * HIDDEN * DIM;
    bad += check("last norm", m.last_norm[3] == p[3]);
    p = header[5] > 0 ? x : p + DIM + CONTEXT * SIZE;
    bad += check("output", *tn_at(&m.output.f32, 1, 2) == p[DIM + 2]);
    tn_model_free(&m);
    return bad;
}

static int test_runs(const int32_t *header, const tn_tensor *numbers,
                     size_t count)
{
    float one[VOCAB], all[VOCAB], small[VOCAB];
    tn_model m;
    MUST(load(header, numbers, count, &m));
    run(&m, 1, one);
    run(&m, 8, all);
    int bad = check("the tokens in groups", distance(one, all) < 1e-5);
    MUST(tn_model_quantize(&m));
    run(&m, 1, small);
    double d = distance(one, small);
    bad += check("int8", d < 0.1 && d > 0.0);
    tn_model_free(&m);
    return bad;
}

static int test_errors(const int32_t *header, const tn_tensor *numbers)
{
    int32_t odd[TN_HEADER];
    int token[2] = { 1, VOCAB };
    float logits[VOCAB];
    tn_model m = { .shared = 0 };
    tn_state s;
    int bad = check("no file", tn_model_load(&m, "/nowhere/model")
                                   == TN_ERR_FILE);
    bad += check("a file that is cut off",
                 load(header, numbers, SHARED - 1, &m) == TN_ERR_FILE);
    bad += check("a file that is too long",
                 load(header, numbers, SHARED + 1, &m) == TN_ERR_FILE);
    for (int i = 0; i < TN_HEADER; i++) {
        memcpy(odd, header, sizeof odd);
        odd[i] = 0;
        bad += check("a size of 0",
                     load(odd, numbers, SHARED, &m) == TN_ERR_FILE);
    }
    memcpy(odd, header, sizeof odd);
    odd[0] = INT32_MIN;
    bad += check("a negative size",
                 load(odd, numbers, SHARED, &m) == TN_ERR_FILE);
    /* the rotation needs pairs, and a head of 12 / 4 floats has none */
    memcpy(odd, header, sizeof odd);
    odd[0] = 12;
    size_t layer = 2 * 12 + 2 * 12 * 12 + 2 * KV * 3 * 12
                   + 3 * HIDDEN * 12;
    bad += check("a head with 3 floats",
                 load(odd, numbers, VOCAB * 12 + LAYERS * layer + 12
                                        + CONTEXT * 3, &m)
                     == TN_ERR_FILE);
    bad += check("nothing is left behind", m.layers == NULL);
    MUST(load(header, numbers, SHARED, &m));
    MUST(tn_state_create(&s, &m.config));
    bad += check("an unknown token",
                 tn_model_run(&m, &s, token, 2, 0, logits)
                     == TN_ERR_ARG);
    bad += check("a full cache",
                 tn_model_run(&m, &s, token, 1, CONTEXT, logits)
                     == TN_ERR_SHAPE);
    tn_state_free(&s);
    tn_model_free(&m);
    return bad;
}

int main(void)
{
    int32_t header[TN_HEADER] = { DIM, HIDDEN, LAYERS, HEADS, KV,
                                  VOCAB, CONTEXT };
    tn_tensor numbers;
    MUST(tn_create(&numbers, TN_F32, 2, (size_t[]){ 1, ALL }));
    MUST(tn_random(&numbers, 13));
    int failures = test_places(header, &numbers, SHARED);
    failures += test_runs(header, &numbers, SHARED);
    failures += test_errors(header, &numbers);
    header[5] = -VOCAB; /* the output has its own matrix */
    failures += test_places(header, &numbers, ALL);
    failures += test_runs(header, &numbers, ALL);
    tn_free(&numbers);
    printf("model: %d failures\n", failures);
    return failures != 0;
}
