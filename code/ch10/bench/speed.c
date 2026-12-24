/* Time per element of exp, and of the steps of a softmax. */
#include "bench.h"
#include "check.h"
#include "nn.h"

enum { N = 32000 };
static float source[N], x[N], y[N];
static double total;

static void exp_library(void *arg)
{
    (void)arg;
    for (size_t i = 0; i < 4096; i++)
        y[i] = expf(source[i]);
    tn_keep(y);
}
static void exp_c(void *arg)
{
    (void)arg;
    tn_exp_c(source, y, 4096);
    tn_keep(y);
}
static void exp_vectors(void *arg)
{
    (void)arg;
    tn_exp(source, y, 4096);
    tn_keep(y);
}
static void copy(void *arg)
{
    (void)arg;
    memcpy(x, source, sizeof x);
    tn_keep(x);
}

/* The four steps, written in the simplest way. */
static void step_max(void *arg)
{
    float largest = x[0];
    for (size_t i = 1; i < N; i++)
        largest = x[i] > largest ? x[i] : largest;
    *(float *)arg = largest;
}
static void step_exp(void *arg)
{
    for (size_t i = 0; i < N; i++)
        y[i] = x[i] - *(float *)arg;
    tn_exp(y, y, N);
    tn_keep(y);
}
// ANCHOR: sum
static void step_sum(void *arg)
{
    (void)arg;
    total = 0.0;
    for (size_t i = 0; i < N; i++)
        total += (double)y[i];
    tn_keep(&total);
}
// ANCHOR_END: sum
static void step_scale(void *arg)
{
    (void)arg;
    float scale = (float)(1.0 / total);
    for (size_t i = 0; i < N; i++)
        x[i] = y[i] * scale;
    tn_keep(x);
}
static void softmax(void *arg)
{
    (void)arg;
    tn_softmax(x, N);
    tn_keep(x);
}
static void layer_norm(void *arg)
{
    (void)arg;
    tn_layer_norm(source, y, 768, NULL, NULL, 1e-5f);
    tn_keep(y);
}
static void rms_norm(void *arg)
{
    (void)arg;
    tn_rms_norm(source, y, 768, NULL, 1e-5f);
    tn_keep(y);
}

/* Enough calls to make the clock exact. */
typedef struct {
    void (*work)(void *);
    void *arg;
    int times;
} many;
static void repeat(void *arg)
{
    const many *m = arg;
    for (int i = 0; i < m->times; i++)
        m->work(m->arg);
}
static void report(const char *name, void (*work)(void *), void *arg,
                   size_t n)
{
    many m = { work, arg, (int)(200000 / n) + 1 };
    tn_stats t = tn_measure(repeat, &m);
    double per = (double)n * m.times;
    printf("\"%s\",%zu,%.4f,%.4f,%.4f,%.4f\n", name, n, t.median / per,
           t.q1 / per, t.q3 / per, t.min / per);
    fflush(stdout);
}

int main(void)
{
    tn_tensor r;
    float largest = 0.0f;
    MUST(tn_create(&r, TN_F32, 2, (size_t[]){ 1, N }));
    MUST(tn_random(&r, 1));
    for (size_t i = 0; i < N; i++)
        source[i] = 10.0f * tn_f32(&r)[i];
    tn_free(&r);
    puts("what,n,ns_per_element,q1,q3,min");
    report("expf of the C library", exp_library, NULL, 4096);
    report("tn_exp, plain C", exp_c, NULL, 4096);
    report("tn_exp, vectors", exp_vectors, NULL, 4096);
    copy(NULL);
    report("max", step_max, &largest, N);
    report("exp", step_exp, &largest, N);
    report("sum", step_sum, NULL, N);
    report("scale", step_scale, NULL, N);
    report("softmax", softmax, NULL, N);
    report("layer norm", layer_norm, NULL, 768);
    report("RMS norm", rms_norm, NULL, 768);
    return 0;
}
