/* The layer of the library against the formulas in plain.h, in one
   piece and with the tokens arriving in groups of any size. */
#include "../plain.h"
#include "isa.h"
#include "matmul.h"

enum { ROWS = 13, LAYERS = 2 };

/* Largest difference, relative to the largest number. */
static double distance(const tn_tensor *x, const double *want, size_t n)
{
    double most = 0.0, size = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)tn_f32(x)[i] - want[i]);
        most = d <= most ? most : d; /* a NaN stays */
        size = fmax(size, fabs(want[i]));
    }
    return most / size;
}

/* group = how many tokens arrive together */
static double run(const tn_config *c, const tn_layer *w,
                  const tn_tensor *start, const double *want,
                  size_t group)
{
    tn_state s;
    tn_tensor x;
    MUST(tn_state_create(&s, c));
    MUST(tn_create(&x, TN_F32, 2, start->shape));
    memcpy(x.data, start->data, ROWS * c->dim * sizeof(float));
    for (size_t pos = 0; pos < ROWS; pos += group) {
        tn_tensor part;
        size_t rows = pos + group < ROWS ? group : ROWS - pos;
        MUST(tn_slice(&part, &x, 0, pos, rows, 1));
        for (size_t l = 0; l < c->layers; l++)
            MUST(tn_run_layer(&s, l, &w[l], &part, pos));
    }
    double d = distance(&x, want, ROWS * c->dim);
    tn_state_free(&s);
    tn_free(&x);
    return d;
}

static int test_config(const tn_config *c, uint64_t seed)
{
    int bad = 0;
    tn_layer w[LAYERS];
    for (uint64_t l = 0; l < LAYERS; l++)
        w[l] = random_layer(c, seed + l);
    tn_tensor start = random_matrix(ROWS, c->dim, 1.0f, seed + 50);
    double *want = plain_zeros(ROWS * c->dim);
    for (size_t i = 0; i < ROWS * c->dim; i++)
        want[i] = (double)tn_f32(&start)[i];
    for (size_t l = 0; l < LAYERS; l++)
        plain_layer(c, &w[l], want, ROWS, 0);
    for (int isa = 0; isa < 2; isa++) {
        MUST(tn_use_isa(isa ? tn_best_isa() : TN_ISA_C));
        for (size_t group = 1; group <= ROWS; group += 3) {
            double d = run(c, w, &start, want, group);
            if (!(d < 1e-5)) {
                printf("FAIL %zu heads, %zu with keys, groups of %zu: "
                       "%g\n", c->heads, c->kv_heads, group, d);
                bad++;
            }
        }
    }
    /* int8 weights are less exact, but not wrong */
    for (size_t l = 0; l < LAYERS; l++) {
        tn_weights *all[] = { &w[l].q, &w[l].k, &w[l].v, &w[l].o,
                              &w[l].up, &w[l].gate, &w[l].down };
        for (size_t i = 0; i < sizeof all / sizeof all[0]; i++)
            MUST(tn_q8_create(&all[i]->q8, &all[i]->f32));
    }
    double d = run(c, w, &start, want, 1);
    if (!(d < 0.05 && d > 1e-5)) {
        printf("FAIL %zu heads with int8 weights: %g\n", c->heads, d);
        bad++;
    }
    for (size_t l = 0; l < LAYERS; l++) {
        tn_weights *all[] = { &w[l].q, &w[l].k, &w[l].v, &w[l].o,
                              &w[l].up, &w[l].gate, &w[l].down };
        for (size_t i = 0; i < sizeof all / sizeof all[0]; i++)
            tn_q8_free(&all[i]->q8);
        free_layer(&w[l]);
    }
    tn_free(&start);
    free(want);
    return bad;
}

/* The product without packing, against the bound of chapter 2 */
static int test_rows_product(void)
{
    int bad = 0;
    for (size_t m = 0; m < 4; m++)
        for (size_t n = 0; n < 40; n += 7)
            for (size_t k = 0; k < 70; k += 13) {
                tn_tensor x = random_matrix(m, k, 1.0f, 1), flipped;
                tn_tensor w = random_matrix(n, k, 1.0f, 2);
                tn_tensor y = random_matrix(m, n, 1.0f, 3);
                tn_tensor y0 = random_matrix(m, n, 1.0f, 3);
                MUST(tn_matmul_rows(&y, &x, &w, (int)(n % 3)));
                MUST(tn_transpose(&flipped, &w, 0, 1));
                bad += tn_check_matmul(&y, &y0, &x, &flipped) > 1.0;
                tn_free(&x);
                tn_free(&w);
                tn_free(&y);
                tn_free(&y0);
            }
    return bad;
}

static int test_errors(void)
{
    tn_config c = { .dim = 32, .hidden = 8, .layers = 1, .heads = 4,
                    .kv_heads = 2, .vocab = 1, .context = 4 };
    tn_config odd = c;
    tn_state s;
    odd.kv_heads = 3; /* not a divisor of the heads */
    int bad = tn_state_create(&s, &odd) != TN_ERR_ARG;
    MUST(tn_state_create(&s, &c));
    tn_layer w = random_layer(&c, 1);
    tn_tensor x = random_matrix(2, 32, 1.0f, 1);
    bad += tn_run_layer(&s, 0, &w, &x, 3) != TN_ERR_SHAPE;
    bad += tn_run_layer(&s, 1, &w, &x, 0) != TN_ERR_ARG;
    bad += tn_run_layer(&s, 0, &w, &x, 2) != TN_OK;
    tn_free(&x);
    free_layer(&w);
    tn_state_free(&s);
    return bad;
}

int main(void)
{
    static const size_t heads[][2] = { { 1, 1 }, { 4, 4 }, { 4, 2 },
                                       { 8, 1 } };
    int failures = test_rows_product() + test_errors();
    for (size_t i = 0; i < 4; i++) {
        tn_config c = { .dim = 48, .hidden = 100, .layers = LAYERS,
                        .heads = heads[i][0], .kv_heads = heads[i][1],
                        .vocab = 1, .context = ROWS + 2 };
        failures += test_config(&c, i + 1);
    }
    printf("transformer layers: %d failures\n", failures);
    return failures != 0;
}
