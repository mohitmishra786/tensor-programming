/* silu(h) * g for arrays of n floats: four loops over whole arrays, the
   same loops over blocks of 256, and one loop.
   Usage: fuse             time for many n
          fuse WAY N RUNS  only the work, for cachegrind */
#include "bench.h"
#include "check.h"
#include "nn.h"
#include "vexp.h"

typedef struct {
    float *h, *g, *t;
    size_t n;
} arrays;

// ANCHOR: loops
static void four_loops(void *arg)
{
    const arrays *a = arg;
    float *h = a->h, *t = a->t;
    const float *g = a->g;
    for (size_t i = 0; i < a->n; i++)
        t[i] = -h[i];
    tn_exp(t, t, a->n);
    for (size_t i = 0; i < a->n; i++)
        h[i] = h[i] / (1.0f + t[i]);
    for (size_t i = 0; i < a->n; i++)
        h[i] *= g[i];
    tn_keep(h);
}
// ANCHOR_END: loops

static void blocks(void *arg)
{
    const arrays *a = arg;
    tn_silu_times(a->h, a->g, a->n);
    tn_keep(a->h);
}

#if defined(__x86_64__)
// ANCHOR: one
TN_AVX2 static void one_loop(void *arg)
{
    const arrays *a = arg;
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    for (size_t i = 0; i + 8 <= a->n; i += 8) {
        __m256 h = _mm256_loadu_ps(a->h + i);
        __m256 e = tn_vexp_avx2(_mm256_sub_ps(zero, h));
        h = _mm256_div_ps(h, _mm256_add_ps(one, e));
        h = _mm256_mul_ps(h, _mm256_loadu_ps(a->g + i));
        _mm256_storeu_ps(a->h + i, h);
    }
    tn_keep(a->h);
}
// ANCHOR_END: one
#else
static void one_loop(void *arg)
{
    const arrays *a = arg;
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (size_t i = 0; i + 4 <= a->n; i += 4) {
        float32x4_t h = vld1q_f32(a->h + i);
        float32x4_t e = tn_vexp_neon(vnegq_f32(h));
        h = vdivq_f32(h, vaddq_f32(one, e));
        vst1q_f32(a->h + i, vmulq_f32(h, vld1q_f32(a->g + i)));
    }
    tn_keep(a->h);
}
#endif

static void (*const way[])(void *) = { four_loops, blocks, one_loop };
static const char *const name[] = { "four loops", "blocks",
                                    "one loop" };

static arrays make(size_t n)
{
    arrays a = { malloc(n * 4), malloc(n * 4), malloc(n * 4), n };
    if (a.h == NULL || a.g == NULL || a.t == NULL)
        exit(1);
    for (size_t i = 0; i < n; i++) {
        /* silu(h) * g gives h again, so h does not shrink to zero from
           one run to the next. For h from -1 to 0 this is stable. */
        a.h[i] = -(float)(i % 16) / 16.0f - 0.03125f;
        a.g[i] = 1.0f + expf(-a.h[i]);
        a.t[i] = 0.0f;
    }
    return a;
}

typedef struct {
    arrays a;
    void (*work)(void *);
    size_t times;
} job;
static void repeat(void *arg)
{
    job *j = arg;
    for (size_t i = 0; i < j->times; i++)
        j->work(&j->a);
}

int main(int argc, char **argv)
{
    if (argc == 4) {
        int w = atoi(argv[1]);
        job j = { make(strtoul(argv[2], NULL, 10)), NULL,
                  strtoul(argv[3], NULL, 10) };
        if (w < 0) /* only the setup */
            return 0;
        j.work = way[w];
        repeat(&j);
        return 0;
    }
    puts("n,way,ns_per_element,q1,q3,min");
    for (size_t n = 1024; n <= (size_t)1 << 24; n *= 4)
        for (int w = 0; w < 3; w++) {
            job j = { make(n), way[w], ((size_t)1 << 20) / n + 1 };
            tn_stats t = tn_measure(repeat, &j);
            double per = (double)n * (double)j.times;
            printf("%zu,\"%s\",%.4f,%.4f,%.4f,%.4f\n", n, name[w],
                   t.median / per, t.q1 / per, t.q3 / per, t.min / per);
            fflush(stdout);
            free(j.a.h);
            free(j.a.g);
            free(j.a.t);
        }
    return 0;
}
