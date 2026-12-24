/* The speed of one dot product for each format and instruction. The
   vectors fit into the L1 cache. */
#include "bench.h"
#include "check.h"
#include "half.h"
#include "quant.h"
#include "vec.h"

enum { N = 2048, TIMES = 200 };
static float w[N], x[N];
static uint16_t half[N], brain[N];
static int8_t a[N], b[N];
static float sum;
static int32_t whole;

static void run_f32(void *arg)
{
    (void)arg;
    for (int t = 0; t < TIMES; t++) {
        sum = tn_dot(w, x, N);
        tn_keep(&sum);
    }
}
static void run_f16(void *arg)
{
    (void)arg;
    for (int t = 0; t < TIMES; t++) {
        sum = tn_dot_f16(half, x, N);
        tn_keep(&sum);
    }
}
static void run_bf16(void *arg)
{
    (void)arg;
    for (int t = 0; t < TIMES; t++) {
        sum = tn_dot_bf16(brain, x, N);
        tn_keep(&sum);
    }
}
static void run_i8(void *arg)
{
    const tn_dot_i8_way *way = arg;
    for (int t = 0; t < TIMES; t++) {
        whole = way->dot(a, b, N);
        tn_keep(&whole);
    }
}

static void report(const char *format, const char *with,
                   void (*work)(void *), void *arg)
{
    tn_stats t = tn_measure(work, arg);
    double each = (double)N * TIMES;
    printf("%s,%s,%.4f,%.4f,%.4f,%.4f\n", format, with, t.median / each,
           t.q1 / each, t.q3 / each, t.min / each);
    fflush(stdout);
}

int main(void)
{
    tn_tensor r;
    MUST(tn_create(&r, TN_F32, 2, (size_t[]){ 2, N }));
    MUST(tn_random(&r, 1));
    memcpy(w, tn_f32(&r), sizeof w);
    memcpy(x, tn_f32(&r) + N, sizeof x);
    tn_free(&r);
    for (int i = 0; i < N; i++) {
        half[i] = tn_to_f16(w[i]);
        brain[i] = tn_to_bf16(w[i]);
    }
    tn_q8_row(w, a, N);
    tn_q8_row(x, b, N);
    puts("format,with,ns_per_multiply_add,q1,q3,min");
    report("f32", "fma", run_f32, NULL);
    report("half", "fma", run_f16, NULL);
    report("bfloat16", "fma", run_bf16, NULL);
    tn_dot_i8_way way[4];
    size_t ways = tn_dot_i8_ways(way);
    for (size_t i = 0; i < ways; i++)
        report("int8", way[i].name, run_i8, &way[i]);
    return 0;
}
