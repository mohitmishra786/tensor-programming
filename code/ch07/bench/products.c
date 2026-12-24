/* The packed product of n x n matrices with the plain and the vector
   kernel, the copies alone, and the peak. "asking" is the vector kernel
   when every product asks the system for the sizes of the caches. */
#include "../../ch03/peak.h"
#include "../../ch06/lanes.h"
#include "bench.h"
#include "check.h"
#include "pack.h"

enum { PLAIN, ASKING, VECTOR, COPIES, PEAK, WAYS, STEPS = 1 << 16 };
static const char *const name[] = { "plain kernel", "asking",
                                    "vector kernel", "copies", "peak" };

static size_t up_to(size_t block, size_t left)
{
    return block < left ? block : left;
}

/* The copies that tn_matmul_packed makes with the vector kernel. */
static void copies_only(const tn_tensor *a, const tn_tensor *b,
                        const tn_blocks *bs)
{
    size_t n = a->shape[0], mr = tn_current_kernel()->mr;
    size_t nr = tn_current_kernel()->nr;
    size_t mc = up_to(bs->mc, n + mr), kc = up_to(bs->kc, n);
    size_t nc = up_to(bs->nc, n + nr);
    tn_tensor pa, pb;
    MUST(tn_create(&pa, TN_F32, 1, (size_t[]){ mc * kc }));
    MUST(tn_create(&pb, TN_F32, 1, (size_t[]){ nc * kc }));
    for (size_t j = 0; j < n; j += bs->nc)
        for (size_t p = 0; p < n; p += kc) {
            size_t kk = up_to(kc, n - p);
            tn_pack_b(tn_f32(&pb), tn_at(b, p, j), b->stride[0], kk,
                      up_to(bs->nc, n - j), nr);
            for (size_t i = 0; i < n; i += bs->mc)
                tn_pack_a(tn_f32(&pa), tn_at(a, i, p), a->stride[0],
                          up_to(bs->mc, n - i), kk, mr);
        }
    tn_free(&pa);
    tn_free(&pb);
}

int main(void)
{
    static const size_t ns[] = { 16,  32,  48,   96,   144,  192, 288,
                                 384, 576, 768,  960,  1001, 1024,
                                 1440, 1920 };
    if (tn_best_isa() == TN_ISA_C)
        return 1;
    tn_caches caches = tn_cache_sizes();
    tn_blocks bs = tn_choose_blocks(&caches, tn_current_kernel());
    printf("# mc %zu, kc %zu, nc %zu\n", bs.mc, bs.kc, bs.nc);
    puts("n,way,ns_per_multiply_add,q1,q3,min");
    for (size_t s = 0; s < sizeof ns / sizeof ns[0]; s++) {
        size_t n = ns[s];
        double cube = (double)n * (double)n * (double)n;
        int repeat = 1 + (int)(4e6 / cube);
        tn_tensor a, b, c;
        MUST(tn_create(&a, TN_F32, 2, (size_t[]){ n, n }));
        MUST(tn_create(&b, TN_F32, 2, (size_t[]){ n, n }));
        MUST(tn_create(&c, TN_F32, 2, (size_t[]){ n, n }));
        MUST(tn_random(&a, 1));
        MUST(tn_random(&b, 2));
        MUST(tn_fill(&c, 0.0f));
        double sample[WAYS][TN_RUNS];
        for (int r = -1; r < TN_RUNS; r++)
            for (int w = 0; w < WAYS; w++) {
                MUST(tn_use_isa(w == PLAIN ? TN_ISA_C : tn_best_isa()));
                double start = tn_now(), work = cube * repeat;
                if (w == PEAK) {
                    float x = peak_many(STEPS, 1e-3f, 1e-3f);
                    tn_keep(&x);
                    work = (double)STEPS * peak_accumulators() * LANES;
                }
                for (int i = 0; w != PEAK && i < repeat; i++) {
                    tn_blocks now = bs;
                    if (w == ASKING) {
                        tn_caches found = tn_ask_cache_sizes();
                        now = tn_choose_blocks(&found,
                                               tn_current_kernel());
                    }
                    if (w == COPIES)
                        copies_only(&a, &b, &bs);
                    else
                        MUST(tn_matmul_packed(
                            &c, &a, &b, w == ASKING ? &now : NULL));
                }
                if (r >= 0)
                    sample[w][r] = (tn_now() - start) / work;
            }
        for (int w = 0; w < WAYS; w++) {
            tn_stats t = tn_summary(sample[w], TN_RUNS);
            printf("%zu,%s,%.5f,%.5f,%.5f,%.5f\n", n, name[w], t.median,
                   t.q1, t.q3, t.min);
        }
        fflush(stdout);
        tn_free(&a);
        tn_free(&b);
        tn_free(&c);
    }
    return 0;
}
