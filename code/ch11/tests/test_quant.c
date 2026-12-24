/* Every int8 kernel against the plain loop, the conversion, and the
   product against its error bound. */
#include "../maddubs.h"
#include "../pairs.h"
#include "check.h"
#include "cpu.h"
#include "quant.h"

static uint32_t seed = 1;
static int8_t next(void)
{
    seed = seed * 1664525u + 1013904223u;
    return (int8_t)((int)(seed >> 24) % 255 - 127);
}

static int test_dots(void)
{
    enum { MOST = TN_DOT_I8_MAX };
    int8_t *a = malloc(MOST), *b = malloc(MOST);
    if (a == NULL || b == NULL)
        exit(1);
    tn_dot_i8_way way[4];
    size_t ways = tn_dot_i8_ways(way);
    int bad = 0;
    for (int kind = 0; kind < 3; kind++) {
        for (size_t i = 0; i < MOST; i++) {
            a[i] = kind == 0 ? next() : 127;
            b[i] = kind == 0 ? next() : kind == 1 ? 127 : -127;
        }
        for (size_t w = 0; w < ways; w++) {
            for (size_t n = 0; n < 300; n++) {
                int32_t sum = 0;
                for (size_t i = 0; i < n; i++)
                    sum += a[i + 1] * b[i + 3];
                bad += way[w].dot(a + 1, b + 3, n) != sum;
            }
            bad += way[w].dot(a, b, MOST) != way[0].dot(a, b, MOST);
        }
        bad += kind && way[0].dot(a, b, MOST)
                       != (kind == 1 ? 16129 : -16129) * (int)MOST;
    }
    fprintf(stderr, "kernels:");
    for (size_t w = 0; w < ways; w++)
        fprintf(stderr, " %s", way[w].name);
    fprintf(stderr, "\n");
    free(a);
    free(b);
    return bad;
}

/* The error of each number is at most half the scale. The division by
   the scale is rounded too, so allow a little more. */
static int test_rows(void)
{
    int bad = 0;
    for (size_t n = 1; n < 100; n += 7)
        for (int size = -30; size <= 30; size += 10) {
            tn_tensor x;
            int8_t q[100];
            MUST(tn_create(&x, TN_F32, 2, (size_t[]){ 1, n }));
            MUST(tn_random(&x, n));
            for (size_t i = 0; i < n; i++)
                tn_f32(&x)[i] = ldexpf(tn_f32(&x)[i], size);
            float scale = tn_q8_row(tn_f32(&x), q, n);
            for (size_t i = 0; i < n; i++) {
                float back = (float)q[i] * scale;
                float error = fabsf(back - tn_f32(&x)[i]);
                bad += !(error <= 0.5001f * scale) || q[i] == -128;
            }
            tn_free(&x);
        }
    float zero[3] = { 0.0f, -0.0f, 1e-40f };
    int8_t q[3] = { 1, 1, 1 };
    bad += tn_q8_row(zero, q, 3) != 0.0f || q[0] || q[1] || q[2];
    return bad;
}

/* |sum w x - sum w' x'| <= sum (|w| sx / 2 + |x| sw / 2 + sw sx / 4) */
static int test_product(size_t m, size_t rows, size_t cols, int threads)
{
    tn_tensor x, w, y;
    MUST(tn_create(&x, TN_F32, 2, (size_t[]){ m, cols }));
    MUST(tn_create(&w, TN_F32, 2, (size_t[]){ rows, cols }));
    MUST(tn_create(&y, TN_F32, 2, (size_t[]){ m, rows }));
    MUST(tn_random(&x, 1));
    MUST(tn_random(&w, 2));
    MUST(tn_fill(&y, 1.0f)); /* the product is added to it */
    tn_q8 q;
    MUST(tn_q8_create(&q, &w));
    MUST(tn_q8_matmul(&y, &x, &q, threads));
    int bad = 0;
    for (size_t i = 0; i < m; i++) {
        float top = 0.0f;
        for (size_t p = 0; p < cols; p++)
            top = fmaxf(top, fabsf(*tn_at(&x, i, p)));
        double sx = (double)top / 127;
        for (size_t j = 0; j < rows; j++) {
            double sw = (double)tn_f32(&q.scale)[j];
            double sum = 1.0, bound = 1e-6;
            for (size_t p = 0; p < cols; p++) {
                double a = (double)*tn_at(&x, i, p);
                double b = (double)*tn_at(&w, j, p);
                sum += a * b;
                bound += 1.0001 * (fabs(b) * sx / 2 + fabs(a) * sw / 2
                                   + sw * sx / 4);
            }
            bad += !(fabs((double)*tn_at(&y, i, j) - sum) <= bound);
        }
    }
    tn_q8_free(&q);
    tn_free(&x);
    tn_free(&w);
    tn_free(&y);
    return bad;
}

#if defined(__x86_64__)
#include <immintrin.h>
/* The model in maddubs.h does what the processor does. */
__attribute__((target("avx2"))) static int test_model(void)
{
    uint8_t a[32];
    int8_t b[32], s[32];
    int16_t got[16];
    int bad = 0;
    if (tn_best_isa() != TN_ISA_AVX2)
        return 0;
    for (int run = 0; run < 10000; run++) {
        for (int i = 0; i < 32; i++) {
            a[i] = (uint8_t)(next() + 128);
            b[i] = run % 2 && next() > 0 ? -128 : next();
        }
        __m256i va = _mm256_loadu_si256((const void *)a);
        __m256i vb = _mm256_loadu_si256((const void *)b);
        _mm256_storeu_si256((void *)got, _mm256_maddubs_epi16(va, vb));
        for (int i = 0; i < 16; i++)
            bad += got[i] != maddubs(a + 2 * i, b + 2 * i);
        _mm256_storeu_si256((void *)s, _mm256_sign_epi8(vb, va));
        for (int i = 0; i < 32; i++)
            bad += s[i] != sign(b[i], (int8_t)a[i]);
    }
    return bad;
}
#else
static int test_model(void)
{
    return 0;
}
#endif

#if HAVE_PAIRS
static int test_pairs(void)
{
    enum { N = 176 };
    int8_t a[2 * N], b[2 * N], pa[2 * N], pb[2 * N];
    int bad = 0;
    if (!tn_cpu_features().i8mm)
        return 0;
    for (int i = 0; i < 2 * N; i++) {
        a[i] = next();
        b[i] = next();
    }
    for (size_t n = 16; n <= N; n += 16) {
        int32_t one[4], two[4];
        pack_pair(a, a + N, pa, n);
        pack_pair(b, b + N, pb, n);
        pair_product(pa, pb, n, one);
        pair_unpacked(a, a + N, b, b + N, n, two);
        for (int i = 0; i < 4; i++) {
            int32_t sum = tn_dot_i8(a + i / 2 * N, b + i % 2 * N, n);
            bad += one[i] != sum || two[i] != sum;
        }
    }
    return bad;
}
#else
static int test_pairs(void)
{
    return 0;
}
#endif

int main(void)
{
    int failures = test_dots() + test_rows() + test_model()
                   + test_pairs();
    for (int isa = 0; isa < 2; isa++) {
        MUST(tn_use_isa(isa ? tn_best_isa() : TN_ISA_C));
        for (size_t m = 0; m <= 3; m++)
            for (size_t rows = 0; rows < 20; rows += 3)
                for (size_t cols = 0; cols < 80; cols += 13)
                    failures += test_product(m, rows, cols,
                                             (int)(rows % 4));
    }
    printf("int8 kernels and products: %d failures\n", failures);
    return failures != 0;
}
