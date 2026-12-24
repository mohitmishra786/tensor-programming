/* A tile with fewer rows than the kernel has: the full kernel and a
   small tile in between, against a kernel for that number of rows. */
#include "bench.h"
#include "check.h"
#include "pack.h"

/* from the solution of exercise 2 */
void kernel_rows(size_t m, size_t k, const float *a, const float *b,
                 float *c, ptrdiff_t rs);

enum { K = 256, CALLS = 2000 };

int main(void)
{
    if (tn_best_isa() == TN_ISA_C)
        return 1;
    const tn_kernel *kernel = tn_current_kernel();
    size_t mr = kernel->mr, nr = kernel->nr;
    tn_tensor a, b, c;
    MUST(tn_create(&a, TN_F32, 2, (size_t[]){ K, mr }));
    MUST(tn_create(&b, TN_F32, 2, (size_t[]){ K, nr }));
    MUST(tn_create(&c, TN_F32, 2, (size_t[]){ mr, nr }));
    MUST(tn_random(&a, 1));
    MUST(tn_random(&b, 2));
    MUST(tn_fill(&c, 0.0f));
    puts("rows,way,ns_per_call,q1,q3,min");
    for (size_t m = 1; m <= mr; m++) {
        double sample[2][TN_RUNS];
        for (int r = -1; r < TN_RUNS; r++)
            for (int w = 0; w < 2; w++) {
                double start = tn_now();
                for (int i = 0; i < CALLS; i++)
                    if (w == 0)
                        tn_kernel_edge(kernel, K, tn_f32(&a),
                                       tn_f32(&b), tn_f32(&c),
                                       (ptrdiff_t)nr, m, nr);
                    else
                        kernel_rows(m, K, tn_f32(&a), tn_f32(&b),
                                    tn_f32(&c), (ptrdiff_t)nr);
                if (r >= 0)
                    sample[w][r] = (tn_now() - start) / CALLS;
            }
        for (int w = 0; w < 2; w++) {
            tn_stats s = tn_summary(sample[w], TN_RUNS);
            printf("%zu,%s,%.2f,%.2f,%.2f,%.2f\n", m,
                   w ? "rows" : "edge", s.median, s.q1, s.q3, s.min);
        }
    }
    tn_free(&a);
    tn_free(&b);
    tn_free(&c);
    return 0;
}
