/* The same two loops in plain C, with a permission to reorder, and from
   the library. Built with -fopenmp-simd. */
#include <stdio.h>

#include "../lanes.h"
#include "bench.h"
#include "check.h"
#include "vec.h"

enum { N = 1920, REPEAT = 200 };

// ANCHOR: permission
static float dot_simd(const float *x, const float *y, size_t n)
{
    float sum = 0.0f;
#pragma omp simd reduction(+ : sum)
    for (size_t i = 0; i < n; i++)
        sum += x[i] * y[i];
    return sum;
}
// ANCHOR_END: permission

/* The same function, and the compiler may use AVX2. */
TARGET static float dot_simd_avx2(const float *x, const float *y,
                                  size_t n)
{
    float sum = 0.0f;
#pragma omp simd reduction(+ : sum)
    for (size_t i = 0; i < n; i++)
        sum += x[i] * y[i];
    return sum;
}

TARGET static void axpy_avx2(float a, const float *restrict x,
                             float *restrict y, size_t n)
{
    for (size_t i = 0; i < n; i++)
        y[i] += a * x[i];
}

static const struct {
    const char *name;
    float (*dot)(const float *, const float *, size_t);
    void (*axpy)(float, const float *, float *, size_t);
} way[] = {
    { "dot plain C", tn_dot_c, NULL },
    { "dot omp simd", dot_simd, NULL },
    { "dot omp simd wide", dot_simd_avx2, NULL },
    { "dot library", tn_dot, NULL },
    { "axpy plain C", NULL, tn_axpy_c },
    { "axpy plain C wide", NULL, axpy_avx2 },
    { "axpy library", NULL, tn_axpy },
};
enum { WAYS = sizeof way / sizeof way[0] };

int main(void)
{
    if (tn_best_isa() == TN_ISA_C)
        return 1;
    tn_tensor x, y;
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ 1, N }));
    MUST(tn_create(&y, TN_F32, 2, (size_t[]){ 1, N }));
    MUST(tn_random(&x, 1));
    MUST(tn_random(&y, 2));
    double sample[WAYS][TN_RUNS];
    for (int r = -1; r < TN_RUNS; r++)
        for (int w = 0; w < WAYS; w++) {
            double start = tn_now();
            for (int i = 0; i < REPEAT; i++) {
                tn_keep(tn_f32(&x));
                if (way[w].dot != NULL) {
                    float s = way[w].dot(tn_f32(&x), tn_f32(&y), N);
                    tn_keep(&s);
                } else {
                    way[w].axpy(1e-6f, tn_f32(&x), tn_f32(&y), N);
                }
            }
            double t = tn_now() - start;
            if (r >= 0)
                sample[w][r] = t / ((double)REPEAT * N);
        }
    puts("way,ns_per_element,q1,q3,min");
    for (int w = 0; w < WAYS; w++) {
        tn_stats s = tn_summary(sample[w], TN_RUNS);
        printf("%s,%.5f,%.5f,%.5f,%.5f\n", way[w].name, s.median, s.q1,
               s.q3, s.min);
    }
    tn_free(&x);
    tn_free(&y);
    return 0;
}
