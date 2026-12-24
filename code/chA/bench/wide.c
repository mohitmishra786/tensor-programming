/* The kernels of this appendix next to those of the library */
#include "../../ch03/peak.h"
#include "../amx.h"
#include "../wide.h"
#include "bench.h"
#include "check.h"
#include "pack.h"
#include "quant.h"

enum { K = 128, CALLS = 800, N = 960, STEPS = 1 << 15 };
static tn_tensor a, b, c, sa, sb, sc;
static float sum;

static void lib_peak(void *arg)
{
    (void)arg;
    sum = peak_many(STEPS, 1e-3f, 1e-3f);
    tn_keep(&sum);
}
static void new_peak(void *arg)
{
    (void)arg;
    sum = wide_peak(STEPS, 1e-3f, 1e-3f);
    tn_keep(&sum);
}
static void lib_kernel(void *arg)
{
    const tn_kernel *k = arg;
    for (int i = 0; i < CALLS; i++)
        k->run(K, tn_f32(&sa), tn_f32(&sb), tn_f32(&sc),
               (ptrdiff_t)k->nr);
}
static void new_kernel(void *arg)
{
    const wide_kernel *k = arg;
    for (int i = 0; i < CALLS; i++)
        k->run(K, tn_f32(&sa), tn_f32(&sb), tn_f32(&sc),
               (ptrdiff_t)k->nr, k->mr, k->nr);
}
static void lib_product(void *arg)
{
    (void)arg;
    MUST(tn_matmul_packed(&c, &a, &b, NULL));
}
static void new_product(void *arg)
{
    MUST(wide_matmul(arg, &c, &a, &b));
}

enum { LONG = 2048, WORK = 1 << 18 };
static int8_t i8a[32 * LONG], i8b[32 * LONG];
static int32_t tile[32 * 32];
static size_t depth; /* k of the int8 products */
static void dots(void *arg)
{
    tn_dot_i8_fn *dot = tn_current_dot_i8();
    (void)arg;
    for (size_t t = 0; t < WORK / 16 / depth; t++)
        for (size_t i = 0; i < 32; i++)
            for (size_t j = 0; j < 32; j++)
                tile[i * 32 + j] += dot(i8a + i * depth,
                                        i8b + j * depth, depth);
    tn_keep(tile);
}
static void tiles(void *arg)
{
    (void)arg;
    for (size_t t = 0; t < WORK / depth; t++)
        amx_kernel(depth, i8a, depth, i8b, tile);
    tn_keep(tile);
}
static void tiles_peak(void *arg)
{
    (void)arg;
    amx_peak(WORK / 64);
}

static void report(const char *what, const char *with, double work,
                   void (*run)(void *), void *arg)
{
    tn_stats t = tn_measure(run, arg);
    printf("%s,\"%s\",%.5f,%.5f,%.5f,%.5f\n", what, with,
           t.median / work, t.q1 / work, t.q3 / work, t.min / work);
    fflush(stdout);
}

static void create(tn_tensor *t, size_t rows, size_t cols)
{
    MUST(tn_create(t, TN_F32, 2, (size_t[]){ rows, cols }));
    MUST(tn_random(t, rows + cols));
}

int main(void)
{
    const double cube = (double)N * N * N;
    tn_kernel lib = *tn_current_kernel();
    const char *isa = tn_isa_name(tn_current_isa());
    wide_kernel list[2];
    size_t count = wide_kernels(list);
    create(&a, N, N);
    create(&b, N, N);
    create(&c, N, N);
    create(&sa, K, 64);
    create(&sb, K, 192);
    create(&sc, 64, 192);
    puts("what,with,ns_per_multiply_add,q1,q3,min");
    if (peak_lanes())
        report("peak", isa,
               (double)STEPS * peak_accumulators() * peak_lanes(),
               lib_peak, NULL);
    report("kernel", isa, (double)CALLS * K * (double)(lib.mr * lib.nr),
           lib_kernel, &lib);
    report("product", isa, cube, lib_product, NULL);
    for (size_t w = 0; w < count; w++) {
        if (w == 0)
            report("peak", list[w].name,
                   (double)STEPS * 12 * (double)wide_lanes(), new_peak,
                   NULL);
        report("kernel", list[w].name,
               (double)CALLS * K * (double)(list[w].mr * list[w].nr),
               new_kernel, &list[w]);
        report("product", list[w].name, cube, new_product, &list[w]);
    }
    for (int i = 0; i < 32 * LONG; i++) {
        i8a[i] = (int8_t)(i % 251 - 125);
        i8b[i] = (int8_t)(i % 247 - 123);
    }
    tn_dot_i8_way way[4];
    size_t ways = tn_dot_i8_ways(way);
    for (depth = 64; depth <= LONG; depth *= 2) {
        char what[24];
        snprintf(what, sizeof what, "int8 k=%zu", depth);
        report(what, way[ways - 1].name, 1024.0 * WORK / 16, dots, NULL);
        if (amx_start()) {
            report(what, "AMX", 1024.0 * WORK, tiles, NULL);
            amx_stop();
        }
    }
    if (amx_start()) {
        report("int8 peak", "AMX", 1024.0 * WORK, tiles_peak, NULL);
        amx_stop();
    }
    tn_free(&a);
    tn_free(&b);
    tn_free(&c);
    tn_free(&sa);
    tn_free(&sb);
    tn_free(&sc);
    return 0;
}
