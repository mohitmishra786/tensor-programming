/* The functions of nn.h against the same formulas in double. */
#include "check.h"
#include "../ulp.h"
#include "nn.h"
#include "vexp.h"

/* Bound on the error of tn_exp in units of the last place.
   bench/exp_error.c tries every float and finds 1.0137. */
#define MOST_ULPS 1.02

static int test_exp(void (*f)(const float *, float *, size_t),
                    const char *name)
{
    enum { N = 1024 };
    static float x[N], y[N];
    double worst = 0.0;
    int bad = 0;
    /* a sample of all floats between -104 and 89 */
    for (int sign = 0; sign < 2; sign++) {
        uint32_t end = tn_bits_of(sign ? 104.0f : 89.0f);
        for (uint32_t bits = 0; bits < end;) {
            size_t n = 0;
            for (; n < N && bits < end; bits += 10007)
                x[n++] = tn_float_of(bits | (uint32_t)sign << 31);
            f(x, y, n);
            for (size_t i = 0; i < n; i++)
                worst = fmax(worst, ulps(y[i], exp((double)x[i])));
        }
    }
    /* every length, and no write outside of it */
    for (size_t n = 0; n < 40; n++) {
        for (size_t i = 0; i < 48; i++) {
            x[i] = (float)i / 8.0f;
            y[i] = -1.0f;
        }
        f(x, y, n);
        for (size_t i = 0; i < 48; i++)
            bad += i < n ? !(ulps(y[i], exp((double)x[i])) <= MOST_ULPS)
                         : y[i] != -1.0f;
    }
    float special[] = { 0.0f, -0.0f, INFINITY, -INFINITY, NAN, 1e30f,
                        -1e30f, 88.8f, -104.0f };
    f(special, special, 9);
    bad += special[0] != 1.0f || special[1] != 1.0f
           || special[2] != INFINITY || special[3] != 0.0f
           || !isnan(special[4]) || special[5] != INFINITY
           || special[6] != 0.0f || special[7] != INFINITY
           || special[8] != 0.0f;
    bad += !(worst <= MOST_ULPS);
    fprintf(stderr, "%s: exp is off by at most %.3f ulp, %d failures\n",
            name, worst, bad);
    return bad;
}

/* Largest difference of f and g, relative to the largest |g|. */
static double distance(const float *f, const double *g, size_t n)
{
    double most = 0.0, size = 1e-300;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)f[i] - g[i]);
        most = d <= most ? most : d; /* a NaN stays */
        size = fmax(size, fabs(g[i]));
    }
    return most / size;
}

static int test_rows(size_t n, float offset, uint64_t seed)
{
    tn_tensor tx, tg;
    MUST(tn_create(&tx, TN_F32, 2, (size_t[]){ 1, n }));
    MUST(tn_create(&tg, TN_F32, 2, (size_t[]){ 1, n }));
    MUST(tn_random(&tx, seed));
    MUST(tn_random(&tg, seed + 1));
    float *x = tn_f32(&tx), *g = tn_f32(&tg);
    float *y = malloc(n * sizeof *y);
    double *want = malloc(n * sizeof *want);
    if (y == NULL || want == NULL)
        exit(1);
    double sum = 0.0, squares = 0.0, spread = 0.0, top = -INFINITY;
    for (size_t i = 0; i < n; i++) {
        x[i] = 20.0f * x[i] + offset;
        sum += (double)x[i];
        squares += (double)x[i] * (double)x[i];
        top = fmax(top, (double)x[i]);
    }
    double mean = sum / (double)n, all = 0.0, eps = (double)1e-5f;
    for (size_t i = 0; i < n; i++) {
        spread += ((double)x[i] - mean) * ((double)x[i] - mean);
        all += exp((double)x[i] - top);
    }
    int bad = 0;
    /* rounding in the scale and in a few operations for each element */
    double most = 1e-6;
    for (size_t i = 0; i < n; i++)
        want[i] = exp((double)x[i] - top) / all;
    memcpy(y, x, n * sizeof *y);
    tn_softmax(y, n);
    bad += !(distance(y, want, n) <= 4 * most);

    for (size_t i = 0; i < n; i++)
        want[i] = ((double)x[i] - mean)
                  / sqrt(spread / (double)n + eps) * (double)g[i]
                  + (double)g[i];
    tn_layer_norm(x, y, n, g, g, 1e-5f);
    bad += !(distance(y, want, n) <= most);

    /* the sum of squares is a float sum, so it gets its own bound */
    for (size_t i = 0; i < n; i++)
        want[i] = (double)x[i] / sqrt(squares / (double)n + eps)
                  * (double)g[i];
    tn_rms_norm(x, y, n, g, 1e-5f);
    bad += !(distance(y, want, n)
             <= most + tn_gamma((double)n, 0x1p-24));

    for (size_t i = 0; i < n; i++)
        want[i] = (double)x[i] / (1.0 + exp(-(double)x[i]))
                  * (double)g[i];
    memcpy(y, x, n * sizeof *y);
    tn_silu_times(y, g, n);
    bad += !(distance(y, want, n) <= most);
    if (bad)
        printf("FAIL n=%zu offset=%g: %d\n", n, (double)offset, bad);
    free(y);
    free(want);
    tn_free(&tx);
    tn_free(&tg);
    return bad;
}

int main(void)
{
    static const size_t ns[] = { 1,  2,   3,   7,   8,   9,    15,
                                 16, 100, 255, 256, 257, 1000, 32000 };
    int failures = 0;
    for (int isa = 0; isa < 2; isa++) {
        tn_isa use = isa ? tn_best_isa() : TN_ISA_C;
        MUST(tn_use_isa(use));
        failures += test_exp(tn_exp, tn_isa_name(use));
        for (size_t i = 0; i < sizeof ns / sizeof ns[0]; i++)
            for (int o = -1; o <= 1; o++)
                failures += test_rows(ns[i], (float)o * 1000.0f, i);
    }
    printf("exp, softmax, the two norms and silu: %d failures\n",
           failures);
    return failures != 0;
}
