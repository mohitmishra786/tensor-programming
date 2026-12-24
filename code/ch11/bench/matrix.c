/* A square matrix times a vector, with weights in four formats. */
#include "../../ch08/team.h"
#include "bench.h"
#include "check.h"
#include "half.h"
#include "quant.h"
#include "vec.h"

typedef enum { F32, HALF, BRAIN, INT8 } format;
static const char *const name[] = { "f32", "half", "bfloat16", "int8" };

typedef struct {
    size_t n;
    format f;
    int threads;
    size_t times;
    tn_tensor w, half, brain, x, y;
    tn_q8 q;
} job;

static void multiply(job *j)
{
    size_t n = j->n;
    const float *x = tn_f32(&j->x);
    float *y = tn_f32(&j->y);
    if (j->f == INT8) {
        MUST(tn_q8_matmul(&j->y, &j->x, &j->q, j->threads));
        return;
    }
#pragma omp parallel for num_threads(j->threads) if (j->threads > 1)
    for (size_t i = 0; i < n; i++)
        y[i] += j->f == F32 ? tn_dot(tn_at(&j->w, i, 0), x, n)
              : j->f == HALF
                  ? tn_dot_f16((uint16_t *)j->half.data + i * n, x, n)
                  : tn_dot_bf16((uint16_t *)j->brain.data + i * n, x, n);
}

static void repeat(void *arg)
{
    job *j = arg;
    for (size_t t = 0; t < j->times; t++)
        multiply(j);
    tn_keep(j->y.data);
}

int main(void)
{
    int all = omp_get_num_procs();
    need_threads(all);
    puts("n,format,threads,ns_per_multiply_add,q1,q3,min");
    for (size_t n = 256; n <= 8192; n *= 2) {
        size_t shape[] = { n, n }, row[] = { 1, n };
        job j = { .n = n, .times = 4000000 / (n * n) + 1 };
        MUST(tn_create(&j.w, TN_F32, 2, shape));
        MUST(tn_create(&j.half, TN_F16, 2, shape));
        MUST(tn_create(&j.brain, TN_BF16, 2, shape));
        MUST(tn_create(&j.x, TN_F32, 2, row));
        MUST(tn_create(&j.y, TN_F32, 2, row));
        MUST(tn_random(&j.w, 1));
        MUST(tn_random(&j.x, 2));
        MUST(tn_fill(&j.y, 0.0f));
        MUST(tn_convert(&j.half, &j.w));
        MUST(tn_convert(&j.brain, &j.w));
        MUST(tn_q8_create(&j.q, &j.w));
        for (int several = 0; several < 2; several++)
            for (int f = F32; f <= INT8; f++) {
                j.f = (format)f;
                j.threads = several ? all : 1;
                if (!several)
                    let_threads_sleep();
                tn_stats t = tn_measure(repeat, &j);
                double each = (double)(n * n) * (double)j.times;
                printf("%zu,%s,%d,%.5f,%.5f,%.5f,%.5f\n", n, name[f],
                       j.threads, t.median / each, t.q1 / each,
                       t.q3 / each, t.min / each);
                fflush(stdout);
            }
        tn_q8_free(&j.q);
        tn_free(&j.w);
        tn_free(&j.half);
        tn_free(&j.brain);
        tn_free(&j.x);
        tn_free(&j.y);
    }
    return 0;
}
